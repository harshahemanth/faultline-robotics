"""Pair comparable recordings by case, re-evaluate them, and gate a candidate."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa

from .evidence import Identity, inspect_episode
from .follow_up import duration, gated_verdict, requested_follow_up
from .scoring import Outcome
from .upright import Upright, UprightRules, upright_rules

SCHEMA = "faultline.comparison/1"
MAX_CASES = 10_000
AXES = ("completion", "constraint")
EXIT = {Outcome.PASS: 0, Outcome.FAIL: 1, Outcome.INSUFFICIENT_DATA: 2}
DATA_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    OverflowError,
    RecursionError,
    pa.ArrowException,
)


def is_episode(path: Path) -> bool:
    return (path / "manifest.json").is_file() or (path / "libero.json").is_file()


def _constraint_changes(before: dict, after: dict) -> tuple[list[dict[str, str]], dict | None]:
    """Compare each named check so an existing failure cannot hide a new one."""

    def index(side: dict) -> dict:
        return {
            (c.get("body"), c.get("name"), c["rule"], c.get("version"), c.get("unit")): c
            for c in side["checks"]
        }

    old = index(before)
    new = index(after)
    if old.keys() != new.keys() or any(old[k]["limit"] != new[k]["limit"] for k in old):
        raise ValueError("Constraint definitions differ")
    changes = []
    new_events = []
    for key, check in old.items():
        previous, current = check["outcome"], new[key]["outcome"]
        if Outcome.INSUFFICIENT_DATA in (previous, current):
            raise ValueError("Incomplete constraint evidence")
        if previous != current:
            if current == Outcome.FAIL:
                new_events.append(new[key]["first_observed"])
            changes.append(
                {
                    **{k: check[k] for k in ("body", "name", "version") if k in check},
                    "rule": check["rule"],
                    "change": "regressed" if current == Outcome.FAIL else "improved",
                }
            )
    # A pre-existing violation may precede the one that actually broke this gate.
    return changes, min(new_events, key=lambda event: event["step"], default=None)


def cases(path: str | Path) -> dict[str, Path]:
    """Accept one episode or one level of named cases. Never silently take an intersection."""
    path = Path(path)
    if not path.is_dir() or path.is_symlink():
        raise ValueError("Expected an existing recording or suite directory")
    if is_episode(path):
        return {"episode": path}
    result = {}
    for entry in sorted(path.iterdir()):
        if entry.is_symlink():
            raise ValueError("Suite entries must not be symlinks")
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        result[entry.name] = entry
        if len(result) > MAX_CASES:
            raise ValueError(f"Suite limit is {MAX_CASES} cases")
    if not result:
        raise ValueError("Empty suite. Provide a recording or a directory of named cases")
    return result


def _simulator_problem(before: Identity, after: Identity) -> str | None:
    """Use the same eligibility test for the CLI suggestion and the opt-in."""
    if not before.simulator or before.simulator != after.simulator:
        return "Simulator mode requires the same named engine"
    if before.policy != after.policy or before.checkpoint_revision != after.checkpoint_revision:
        return "Simulator mode requires an unchanged policy or checkpoint"
    if before.environment != after.environment:
        return "Platform or other runtime dependencies differ"
    if before.configuration != after.configuration:
        return "Execution configuration differs"
    if before.version == after.version:
        return "Simulator mode requires two different versions"
    if (before.input_start is None) != (after.input_start is None):
        return "Simulation inputs must be recorded on both sides"
    if before.assigned_scene != after.assigned_scene:
        return "Task, scene or scoring rules differ"
    if before.assigned_start != after.assigned_start:
        return "Initial state or seed differs"
    return None


def _match(before: Identity, after: Identity, mode: str) -> tuple[str, str]:
    if before.family != after.family:
        raise ValueError("Recording formats differ")
    for item in (before, after):
        if item.simulator and (item.version or "").strip().lower() in (
            "",
            "?",
            "n/a",
            "unknown",
            "unversioned",
            "none",
            "null",
        ):
            raise ValueError("Unknown simulator version. Record both build versions to compare")
    if mode == "simulator":
        if problem := _simulator_problem(before, after):
            raise ValueError(problem)
        # A version change can affect compiled bytes and settling. Match on
        # the assigned inputs only when both sides carry those fingerprints.
        return before.assigned_scene, before.reset or before.assigned_start
    if before.runtime != after.runtime:
        if _simulator_problem(before, after) is None:
            raise ValueError(
                "Simulator version differs. For a deliberate build change use --mode simulator"
            )
        raise ValueError("Simulator build, platform or execution settings differ")
    if before.scene != after.scene:
        raise ValueError("Task, scene or scoring rules differ")
    if before.start != after.start:
        raise ValueError("Initial state or seed differs")
    return before.scene, before.reset or before.start


def _follow_ups(row: dict, baseline: Path, candidate: Path, seconds: float) -> None:
    if row["identity"]["family"] != "task":
        raise ValueError("Follow-up requires Task recordings")
    procedures = set()
    for name, path in (("baseline", baseline), ("candidate", candidate)):
        side = row[name]
        try:
            follow = requested_follow_up(path, side["completion"], seconds)
        except ValueError as error:
            # Do not expose decoder, filesystem or Parquet diagnostics in reports.
            if type(error) is not ValueError:
                raise
            raise ValueError(f"{name.capitalize()} follow-up: {error}") from error
        side["follow_up"] = asdict(follow) if follow else None
        side["gate_verdict"] = gated_verdict(side["verdict"], follow)
        if follow:
            if follow.issue:
                raise ValueError(f"{name.capitalize()} follow-up: {follow.issue}")
            procedures.add(follow.procedure)
    if len(procedures) > 1:
        raise ValueError("Follow-up procedures differ")
    row["procedure"] = next(iter(procedures), None)


def _pair(
    key: str,
    baseline: Path | None,
    candidate: Path | None,
    points: int,
    upright: tuple[Upright, ...] = (),
    mode: str = "policy",
    follow_up_seconds: float | None = None,
) -> dict:
    regressions: list[str] = []
    improvements: list[str] = []
    row: dict = {
        "case": key,
        "change": "inconclusive",
        "regressions": regressions,
        "improvements": improvements,
    }
    try:
        if baseline is None:
            raise ValueError("Missing baseline case")
        if candidate is None:
            raise ValueError("Missing candidate case")
        before = inspect_episode(baseline, identify=True, upright=upright)
        after = inspect_episode(candidate, identify=True, upright=upright)
        baseline_id, candidate_id = before.identity, after.identity
        if baseline_id is None or candidate_id is None:
            raise ValueError("Missing recording identity")
        row["changes"] = baseline_id.changes(candidate_id)
        row["_start_key"] = _match(baseline_id, candidate_id, mode)
        row["matched_on"] = (
            "assigned" if mode == "simulator" and baseline_id.input_start else "recorded"
        )
        row.update(
            baseline=before.summary(samples=points),
            candidate=after.summary(samples=points),
            identity=baseline_id.describe(),
            candidate_identity=candidate_id.describe(),
            candidate_policy=candidate_id.policy,
        )
        if not before.complete or not after.complete:
            raise ValueError("Incomplete recording. See evidence issues")
        if follow_up_seconds is not None:
            _follow_ups(row, baseline, candidate, follow_up_seconds)
        for axis in AXES:
            if axis == "constraint" and "checks" in row["baseline"]:
                differences, first_new = _constraint_changes(row["baseline"], row["candidate"])
                # Preserve the existing comparison shape for motion-only recordings.
                custom = any("name" in check for check in row["baseline"]["checks"])
                row["constraint_changes" if custom else "motion_changes"] = differences
                if first_new is not None:
                    row["first_new_constraint" if custom else "first_new_motion"] = first_new
                    regressions.append(axis)
                if any(item["change"] == "improved" for item in differences):
                    improvements.append(axis)
                continue
            previous = getattr(before.report, axis)
            current = getattr(after.report, axis)
            if previous != current:
                changes = regressions if previous == Outcome.PASS else improvements
                changes.append(axis)
        if follow_up_seconds is not None:
            left, right = row["baseline"]["follow_up"], row["candidate"]["follow_up"]
            if left and right and left["outcome"] != right["outcome"]:
                target = regressions if right["outcome"] == Outcome.FAIL else improvements
                target.append("follow_up")
        if regressions:
            row["change"] = "regressed"
        elif improvements:
            row["change"] = "improved"
        elif row["candidate"].get("gate_verdict", after.report.verdict) == Outcome.FAIL:
            row["change"] = "still_failing"
        else:
            row["change"] = "unchanged"
    except DATA_ERRORS as error:
        # OS/Parquet diagnostics may contain host paths.
        row["problem"] = (
            str(error)[:240] if type(error) is ValueError else "Cannot read recording data"
        )
    return row


def _labels(baseline: str | Path, candidate: str | Path) -> dict[str, str]:
    """Distinguish matching directory names without exporting absolute host paths."""
    before = Path(baseline).resolve()
    after = Path(candidate).resolve()
    depth = 1
    if before != after:
        while (
            depth < min(3, len(before.parts) - 1, len(after.parts) - 1)
            and before.parts[-depth:] == after.parts[-depth:]
        ):
            depth += 1
    return {
        side: "/".join(path.parts[-depth:])
        for side, path in (("baseline", before), ("candidate", after))
    }


def _transitions(rows: list[dict], axis: str) -> dict[str, int]:
    """Count both directions, even when two changes cancel in the totals."""
    outcomes = [(row["baseline"][axis], row["candidate"][axis]) for row in rows]
    if axis == "follow_up":
        outcomes = [(a["outcome"], b["outcome"]) for a, b in outcomes if a and b]
    losses = outcomes.count((Outcome.PASS, Outcome.FAIL))
    gains = outcomes.count((Outcome.FAIL, Outcome.PASS))
    return {
        "paired": len(outcomes),
        "both_passed": outcomes.count((Outcome.PASS, Outcome.PASS)),
        "both_failed": outcomes.count((Outcome.FAIL, Outcome.FAIL)),
        "lost": losses,
        "gained": gains,
        "changed": losses + gains,
    }


def compare(
    baseline: str | Path,
    candidate: str | Path,
    *,
    gate: str = "all",
    mode: str = "policy",
    follow_up_seconds: float | None = None,
    min_pairs: int = 1,
    workers: int = 1,
    upright: UprightRules = (),
) -> dict:
    """Rescore saved runs without executing a controller or trusting stored verdicts.

    The default gate blocks every candidate failure. With gate="regressions",
    block newly failing completion or constraint checks. Task and LIBERO recordings
    compare each body's translation and rotation independently. Legacy v1 uses
    one motion check. An already failing check can worsen without blocking this
    gate. Incomplete evidence blocks both gates. For Tasks with poses, upright
    replaces the specified bodies' rotation checks on both sides with
    absolute tilt checks. It leaves all other limits in force.

    The default policy mode requires identical simulator builds and recorded
    starts. Simulator mode compares different versions of one engine with the
    same policy, settings and assigned starts, retaining any settling differences.
    Set follow_up_seconds to require completion at every subsequent control
    boundary for successful Tasks. A timed-out task has no follow-up.
    """
    if gate not in ("all", "regressions"):
        raise ValueError("gate must be all or regressions")
    if mode not in ("policy", "simulator"):
        raise ValueError("mode must be policy or simulator")
    if follow_up_seconds is not None:
        follow_up_seconds = duration(follow_up_seconds)
    if type(min_pairs) is not int or not 1 <= min_pairs <= MAX_CASES:
        raise ValueError(f"min_pairs must be between 1 and {MAX_CASES}")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    rules = upright_rules(upright)
    baseline_cases = cases(baseline)
    candidate_cases = cases(candidate)
    keys = sorted(baseline_cases.keys() | candidate_cases.keys())
    if len(keys) > MAX_CASES:
        raise ValueError(f"Comparison limit is {MAX_CASES} cases")

    # Bound the size of evidence curves in large comparison reports.
    points = 80 if len(keys) <= 100 else 20 if len(keys) <= 1000 else 0

    def evaluate(key: str) -> dict:
        return _pair(
            key,
            baseline_cases.get(key),
            candidate_cases.get(key),
            points,
            rules,
            mode,
            follow_up_seconds,
        )

    if workers == 1:
        rows = list(map(evaluate, keys))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(evaluate, keys))

    seen = set()
    cohort = None
    procedure: str | None = None
    for row in rows:
        start_key = row.pop("_start_key", None)
        if row.get("problem"):
            continue
        identity = row["identity"]
        group = (
            identity["family"],
            identity["runtime"],
            row["candidate_identity"]["runtime"],
            identity["policy"],
            row["candidate_policy"],
            identity["checkpoint_revision"],
            row["candidate_identity"]["checkpoint_revision"],
        )
        cohort = cohort or group
        mixed_procedure = bool(
            procedure and row.get("procedure") and procedure != row["procedure"]
        )
        if cohort != group or start_key in seen or mixed_procedure:
            row.pop("constraint_changes", None)
            row.pop("first_new_constraint", None)
            row.pop("motion_changes", None)
            row.pop("first_new_motion", None)
            row.update(
                change="inconclusive",
                regressions=[],
                improvements=[],
                problem="Repeated start"
                if start_key in seen
                else "Mixed follow-up procedures"
                if mixed_procedure
                else "Mixed runtimes or policies",
            )
            continue
        procedure = procedure or row.get("procedure")
        seen.add(start_key)
    counts = {
        change: sum(row["change"] == change for row in rows)
        for change in ("regressed", "improved", "unchanged", "still_failing", "inconclusive")
    }
    matched = [row for row in rows if row["change"] != "inconclusive"]
    paired = len(matched)
    issues = []
    if paired < min_pairs:
        issues.append(f"Need at least {min_pairs} matched cases, found {paired}")
    if counts["inconclusive"]:
        issues.append("One or more cases are missing, incomplete or incompatible")
    for name in ("baseline", "candidate"):
        counts[name + "_failed"] = sum(
            row[name].get("gate_verdict", row[name]["verdict"]) == Outcome.FAIL
            for row in matched
        )
        for axis in AXES:
            counts[name + "_" + axis + "_passed"] = sum(
                row[name][axis] == Outcome.PASS for row in matched
            )
        counts[name + "_completed_with_motion_failure"] = sum(
            row[name]["completion"] == Outcome.PASS and row[name]["constraint"] == Outcome.FAIL
            for row in matched
        )
        if follow_up_seconds is not None:
            follow = [row[name]["follow_up"] for row in matched if row[name]["follow_up"]]
            counts[name + "_follow_up_checked"] = len(follow)
            counts[name + "_follow_up_failed"] = sum(
                x["outcome"] == Outcome.FAIL for x in follow
            )
            counts[name + "_lost_at_end"] = sum(x["at_end"] is False for x in follow)
    transitions = {axis: _transitions(matched, axis) for axis in AXES}
    successes = [
        row
        for row in matched
        if row["baseline"]["completion"] == row["candidate"]["completion"] == Outcome.PASS
    ]
    transitions["constraint_on_shared_successes"] = _transitions(successes, "constraint")
    if follow_up_seconds is not None:
        transitions["follow_up"] = _transitions(matched, "follow_up")
    blocked = counts["candidate_failed"] if gate == "all" else counts["regressed"]
    verdict = Outcome.INSUFFICIENT_DATA if issues else Outcome.FAIL if blocked else Outcome.PASS
    return {
        "schema": SCHEMA,
        "labels": _labels(baseline, candidate),
        "verdict": verdict,
        "gate": gate,
        "mode": mode,
        "transitions": transitions,
        "follow_up_seconds": follow_up_seconds,
        "procedure": procedure,
        "min_pairs": min_pairs,
        "total": len(rows),
        "paired": paired,
        "counts": counts,
        "issues": issues,
        "cases": rows,
    }
