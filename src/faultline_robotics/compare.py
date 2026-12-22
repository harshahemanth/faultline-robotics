"""Pair comparable recordings by case, re-evaluate them, and gate a candidate."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa

from .evidence import inspect_episode
from .scoring import Outcome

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


def _pair(key: str, baseline: Path | None, candidate: Path | None, points: int) -> dict:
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
        before = inspect_episode(baseline, identify=True)
        after = inspect_episode(candidate, identify=True)
        baseline_id, candidate_id = before.identity, after.identity
        if baseline_id is None or candidate_id is None:
            raise ValueError("Missing recording identity")
        if baseline_id.family != candidate_id.family:
            raise ValueError("Recording formats differ")
        for field, label in (
            ("runtime", "Simulator build or platform"),
            ("scene", "Task, scene or scoring rules"),
            ("start", "Initial state or seed"),
        ):
            if getattr(baseline_id, field) != getattr(candidate_id, field):
                raise ValueError(f"{label} differs")
        row.update(
            baseline=before.summary(samples=points),
            candidate=after.summary(samples=points),
            identity=baseline_id.describe(),
            candidate_policy=candidate_id.policy,
        )
        if not before.complete or not after.complete:
            raise ValueError("Incomplete recording. See evidence issues")
        for axis in AXES:
            previous = getattr(before.report, axis)
            current = getattr(after.report, axis)
            if previous != current:
                changes = regressions if previous == Outcome.PASS else improvements
                changes.append(axis)
        if regressions:
            row["change"] = "regressed"
        elif improvements:
            row["change"] = "improved"
        elif after.report.verdict == Outcome.FAIL:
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


def compare(
    baseline: str | Path,
    candidate: str | Path,
    *,
    gate: str = "all",
    min_pairs: int = 1,
    workers: int = 1,
) -> dict:
    """Rescore saved runs without executing a controller or trusting stored verdicts.

    The default gate blocks every candidate failure. With gate="regressions",
    only transitions from PASS to FAIL on completion or overall motion count as
    regressions. If motion already failed, a larger movement or a different
    affected object can pass the gate. Incomplete evidence blocks both gates.
    """
    if gate not in ("all", "regressions"):
        raise ValueError("gate must be all or regressions")
    if type(min_pairs) is not int or not 1 <= min_pairs <= MAX_CASES:
        raise ValueError(f"min_pairs must be between 1 and {MAX_CASES}")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    baseline_cases = cases(baseline)
    candidate_cases = cases(candidate)
    keys = sorted(baseline_cases.keys() | candidate_cases.keys())
    if len(keys) > MAX_CASES:
        raise ValueError(f"Comparison limit is {MAX_CASES} cases")

    # Bound the size of evidence curves in large comparison reports.
    points = 80 if len(keys) <= 100 else 20 if len(keys) <= 1000 else 0

    def evaluate(key: str) -> dict:
        return _pair(key, baseline_cases.get(key), candidate_cases.get(key), points)

    if workers == 1:
        rows = list(map(evaluate, keys))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(evaluate, keys))

    seen = set()
    cohort = None
    for row in rows:
        if row.get("problem"):
            continue
        identity = row["identity"]
        group = (
            identity["family"],
            identity["runtime"],
            identity["policy"],
            row["candidate_policy"],
        )
        start_key = (identity["scene"], identity["reset"] or identity["start"])
        cohort = cohort or group
        if cohort != group or start_key in seen:
            row.update(
                change="inconclusive",
                regressions=[],
                improvements=[],
                problem="Repeated start" if start_key in seen else "Mixed runtimes or policies",
            )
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
        counts[name + "_failed"] = sum(row[name]["verdict"] == Outcome.FAIL for row in matched)
        for axis in AXES:
            counts[name + "_" + axis + "_passed"] = sum(
                row[name][axis] == Outcome.PASS for row in matched
            )
    blocked = counts["candidate_failed"] if gate == "all" else counts["regressed"]
    verdict = Outcome.INSUFFICIENT_DATA if issues else Outcome.FAIL if blocked else Outcome.PASS
    return {
        "schema": SCHEMA,
        "labels": _labels(baseline, candidate),
        "verdict": verdict,
        "gate": gate,
        "min_pairs": min_pairs,
        "total": len(rows),
        "paired": paired,
        "counts": counts,
        "issues": issues,
        "cases": rows,
    }
