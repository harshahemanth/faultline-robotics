"""Optional, control-rate completion evidence after a successful Task recording."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .evidence import check_files
from .scoring import Outcome, score
from .trace import Task, load

SCHEMA = "faultline.follow-up/1"
FILENAME = "follow-up.json"
MAX_CHECKS = 100_000
MAX_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class FollowUp:
    """Persistence at every required observation, plus the separate endpoint."""

    outcome: Outcome
    procedure: str
    seconds: float
    start_step: int
    expected: int
    observed: int
    at_end: bool | None
    first_loss_step: int | None
    first_loss_s: float | None
    issue: str | None = None
    timeline: str | None = None


def duration(seconds: float) -> float:
    if type(seconds) not in (float, int) or not 0 < seconds <= 86400:
        raise ValueError("Follow-up seconds must be positive, finite and at most 86400")
    return float(seconds)


def _schedule(task: Task, seconds: float) -> range:
    start = task.steps - 1
    interval = task.control_interval
    if start % interval:
        raise ValueError("Follow-up must start on a control boundary")
    count = duration(seconds) / (task.dt * interval)
    if not 1 - 1e-10 <= count <= MAX_CHECKS + 1e-10 or not math.isclose(
        count, round(count), rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError(f"Follow-up must span 1 to {MAX_CHECKS} whole control intervals")
    return range(start + interval, start + (round(count) + 1) * interval, interval)


def fingerprint(path: Path) -> dict[str, str]:
    """Detect an evidence file copied to another episode or a subsequently edited input."""
    check_files(path)
    result = {}
    for name in ("manifest.json", "states.parquet", "context.json"):
        if name == "context.json" and not (path / name).exists():
            continue
        with (path / name).open("rb") as f:
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def _primary(path: Path) -> Task:
    check_files(path)
    if not (path / "manifest.json").is_file() or (path / "start.json").exists():
        raise ValueError("Follow-up requires a Task recording")
    trace = load(path)
    if not isinstance(trace.scenario, Task):
        raise ValueError("Follow-up requires a Task recording")
    if trace.end is not None:
        raise ValueError("Do not continue a terminated or truncated episode")
    report = score(trace)
    if (
        report.completion != Outcome.PASS
        or report.issues
        or report.constraint == Outcome.INSUFFICIENT_DATA
    ):
        raise ValueError("Follow-up requires complete primary evidence and a successful task")
    # Schedule from the observed end, preserving the original budget on disk.
    return replace(trace.scenario, steps=len(trace.samples))


def _procedure(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.isprintable()
        or not value.strip()
        or len(value) > 128
    ):
        raise ValueError(
            "Supply a printable follow-up procedure identifier, up to 128 characters"
        )
    return value


def _evaluate(task: Task, procedure: str, seconds: float, samples: list) -> FollowUp:
    expected = _schedule(task, seconds)
    start = task.steps - 1
    first = None
    end = None
    issue = None
    observed = 0
    for step, sample in zip(expected, samples, strict=False):
        if (
            not isinstance(sample, list)
            or len(sample) != 2
            or type(sample[0]) is not int
            or sample[0] != step
            or type(sample[1]) is not bool
        ):
            issue = f"Missing or invalid follow-up evidence at step {step}"
            break
        observed += 1
        if not sample[1] and first is None:
            first = step
        if step == expected[-1]:
            end = sample[1]
    if len(samples) != len(expected):
        issue = f"Expected {len(expected)} follow-up samples, found {len(samples)}"
    if issue:
        end = None
    outcome = (
        Outcome.INSUFFICIENT_DATA
        if issue
        else Outcome.FAIL
        if first is not None
        else Outcome.PASS
    )
    return FollowUp(
        outcome,
        procedure,
        seconds,
        start,
        len(expected),
        observed,
        end,
        first,
        None if first is None else (first - start) * task.dt,
        issue,
        "".join("1" if entry[1] else "0" for entry in samples)
        if not issue and len(samples) <= 120
        else None,
    )


class FollowUpRecorder:
    """Record a caller-controlled continuation. Never advances or resets a simulator.

    Construct immediately after saving a successful Task. For each absolute
    step in steps, apply the declared continuation for one control interval
    and capture the same completion predicate. Save partial data on interruption.
    """

    def __init__(self, path: str | Path, *, procedure: str, seconds: float = 1.0) -> None:
        self._path = Path(path).resolve(strict=False)
        check_files(Path(path))
        self._file = self._path / FILENAME
        if self._file.exists():
            raise FileExistsError("Follow-up already exists")
        self._task = _primary(self._path)
        self._seconds = duration(seconds)
        self._procedure = _procedure(procedure)
        self._steps = _schedule(self._task, self._seconds)
        self._primary = fingerprint(self._path)
        self._samples: list[list[int | bool | None]] = []

    @property
    def steps(self) -> range:
        """Expected absolute physics indices, one at each control boundary."""
        return self._steps

    def capture(self, step: int, *, completed: bool | np.bool_ | None) -> None:
        index = len(self._samples)
        if index >= len(self.steps) or type(step) is not int or step != self.steps[index]:
            raise ValueError("Expected the next absolute control boundary")
        if completed is not None and not isinstance(completed, bool | np.bool_):
            raise ValueError("completed must be a boolean or None")
        self._samples.append([step, None if completed is None else bool(completed)])

    def save(self) -> FollowUp:
        """Write only the observations and their provenance. Never cache a verdict."""
        if self._primary != fingerprint(self._path):
            raise ValueError("Primary recording changed during follow-up")
        evidence = {
            "schema": SCHEMA,
            "primary": self._primary,
            "procedure": self._procedure,
            "seconds": self._seconds,
            "samples": self._samples,
        }
        text = json.dumps(evidence, allow_nan=False, separators=(",", ":")) + "\n"
        if len(text) > MAX_BYTES:
            raise ValueError("Follow-up exceeds the file size limit")
        with self._file.open("x", encoding="utf-8") as output:
            output.write(text)
        return _evaluate(self._task, self._procedure, self._seconds, self._samples)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate follow-up field")
    return record


def inspect_follow_up(path: str | Path, *, seconds: float | None = None) -> FollowUp:
    """Rescore saved control observations. Reject missing, foreign or mismatched evidence."""
    root = Path(path)
    check_files(root)
    sidecar = root / FILENAME
    if not sidecar.is_file():
        raise ValueError("Missing follow-up.json for a successful task")
    with sidecar.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Follow-up exceeds the file size limit")
    evidence = json.loads(raw, object_pairs_hook=_unique)
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"schema", "primary", "procedure", "seconds", "samples"}
        or evidence["schema"] != SCHEMA
        or not isinstance(evidence["samples"], list)
    ):
        raise ValueError("Invalid follow-up format")
    task = _primary(root)
    if evidence["primary"] != fingerprint(root):
        raise ValueError("Follow-up does not belong to this primary recording")
    recorded = duration(evidence["seconds"])
    if seconds is not None and recorded != duration(seconds):
        raise ValueError("Follow-up duration differs from the requested duration")
    return _evaluate(task, _procedure(evidence["procedure"]), recorded, evidence["samples"])


def requested_follow_up(path: Path, completion: Outcome, seconds: float) -> FollowUp | None:
    """No follow-up applies to a failed task. Never ignore a conflicting sidecar."""
    duration(seconds)
    if completion == Outcome.FAIL and not (path / FILENAME).exists():
        return None
    return inspect_follow_up(path, seconds=seconds)


def gated_verdict(primary: Outcome, follow: FollowUp | None) -> Outcome:
    if follow is None or follow.outcome == Outcome.PASS:
        return primary
    return follow.outcome
