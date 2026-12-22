"""Recompute the frozen paired ACT comparison from raw episodes, ignoring cached reports."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from design import LEROBOT_REV, LIBERO_REV, SPLITS, STARTS_HASH, TASK_HASH

from faultline_robotics.libero import POSES, rescore
from faultline_robotics.scoring import Outcome

WEIGHTS = {
    "A": "9d1e80d6572b2dec057ea96e8f7758f4fc6f60509330fe54a9e8e66b74019350",
    "B": "117a8213f990a891db93ca0de6fd0b63411792fc80a21a0d597df13ba5f4b14c",
}
STARTS = json.loads(Path(__file__).with_name("starts.json").read_text())
BUILD_KEYS = ("platform", "python", "numpy", "robosuite", "mujoco", "torch", "python_train")


def lower(k, n):
    """Lower endpoint for a two-sided 97.5% exact interval on a proportion."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))
        if tail < 0.0125:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def paired_stats(changes):
    """Conservative interval via simultaneous bounds for the two discordant fractions."""
    n = len(changes)
    up, down = changes.count(1), changes.count(-1)
    d = up + down
    minority = min(up, down)
    tail = sum(math.comb(d, k) for k in range(minority + 1)) / 2**d
    return {
        "pairs": n,
        "improved": up,
        "regressed": down,
        "unchanged": n - d,
        "pass_rate_difference_B_minus_A": (up - down) / n,
        "conservative_95_interval": [
            lower(up, n) - (1 - lower(n - down, n)),
            (1 - lower(n - up, n)) - lower(down, n),
        ],
        "two_sided_discordant_sign_p": min(1.0, 2 * tail),
    }


def read_episode(path, index, label):
    report = rescore(path)
    if report.issues or Outcome.INSUFFICIENT_DATA in (report.constraint, report.completion):
        raise ValueError(f"incomplete episode {report.issues}")
    info = json.loads((path / "libero.json").read_text())["run"]
    expected = {
        "split": "paired",
        "seed": 1000 + index,
        "reset_index": index,
        "weights_sha256": WEIGHTS[label],
        "initial_state_sha256": STARTS[index],
        "policy": "LeRobot ACT (simulator state)",
        "seed_train": 2026,
        "updates": 1500,
        "chunk": 8,
        "execute": 4,
        "teacher_height_m": {"A": 0.19, "B": 0.21}[label],
        "starts_sha256": STARTS_HASH,
        "bddl_sha256": TASK_HASH,
        "action_mode": "relative",
        "lerobot_source": LEROBOT_REV,
        "libero_source": LIBERO_REV,
        "train_indices": list(SPLITS["train"]),
    }
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong checkpoint, reset, seed, source revision or split")
    start = info["initial_state_sha256"]
    training = info["train_initial_states"]
    if training != [STARTS[i] for i in SPLITS["train"]] or start in training:
        raise ValueError("wrong or overlapping training starts")
    if type(info.get("quiet_steps")) is not int or info["quiet_steps"] < 25:
        raise ValueError("unconfirmed settling")
    if not all(isinstance(info[k], str) and info[k] for k in BUILD_KEYS):
        raise ValueError("missing runtime version")
    first = next(pq.ParquetFile(path / "poses.parquet").iter_batches(batch_size=1))
    baseline_poses = np.asarray(
        [first.column(i)[0].as_py() for i in range(1, len(POSES))], dtype="<f8"
    )
    baseline = hashlib.sha256(baseline_poses.tobytes()).hexdigest()
    peak = report.max_displacement
    if peak is None or peak.last_m is None:
        raise ValueError("missing motion summary")
    data = {
        "completion": report.completion,
        "constraint": report.constraint,
        "verdict": report.verdict,
        "controls": report.controls,
        "physics_samples": report.physics_samples,
        "peak_neighbor_displacement_mm": peak.peak_m * 1000,
        "peak_step": peak.step,
        "peak_body": peak.body,
        "last_displacement_mm": peak.last_m * 1000,
    }
    if report.first_observed:
        data.update(first_observed=asdict(report.first_observed), first_body=report.first_body)
    return (start, baseline), {k: info[k] for k in BUILD_KEYS}, data


def compare(a, b):
    rows, incomplete, seen = [], [], set()
    reference = None
    for index in SPLITS["paired"]:
        try:
            row = {"index": index}
            identity = None
            pair_build = None
            for label, root in (("A", a), ("B", b)):
                key, build, data = read_episode(root / f"reset-{index:02d}", index, label)
                if (pair_build is not None and pair_build != build) or (
                    reference is not None and reference != build
                ):
                    raise ValueError("runtime differs")
                pair_build = build
                if identity is not None and identity != key:
                    raise ValueError("initial state or settled poses differ")
                identity = key
                row[label] = data
            start, baseline = identity
            if start in seen:
                raise ValueError("repeated initial state")
            reference = pair_build
            seen.add(start)
            row.update(initial_state_sha256=start, settled_poses_sha256=baseline)
            rows.append(row)
        except (OSError, KeyError, ValueError, TypeError, pa.ArrowException) as exc:
            incomplete.append({"index": index, "reason": str(exc)})
    result = {
        "weights_sha256": WEIGHTS,
        "runtime": reference,
        "required_pairs": len(SPLITS["paired"]),
        "complete_pairs": len(rows),
        "incomplete": incomplete,
        "episodes": rows,
    }
    if incomplete:
        return result
    counts = {}
    for label in ("A", "B"):
        counts[label] = {
            "native_success": sum(r[label]["completion"] == Outcome.PASS for r in rows),
            "neighbor_violation": sum(r[label]["constraint"] == Outcome.FAIL for r in rows),
            "combined_pass": sum(r[label]["verdict"] == Outcome.PASS for r in rows),
        }
    changes = [
        int(r["B"]["verdict"] == Outcome.PASS) - int(r["A"]["verdict"] == Outcome.PASS)
        for r in rows
    ]
    result.update(counts=counts, paired=paired_stats(changes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.a, args.b)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    if result["incomplete"]:
        raise SystemExit(2)
