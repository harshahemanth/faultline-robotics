"""Offline evidence for the LIBERO-Object soup task. No simulator import."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .scoring import MotionCheck, Outcome, Report, earliest_violation, motion_checks
from .trace import MotionLimit

SCHEMA = "faultline.libero/1"
TASK = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
BODIES = (
    "alphabet_soup_1",
    "butter_1",
    "cream_cheese_1",
    "milk_1",
    "salad_dressing_1",
    "tomato_sauce_1",
)
HORIZON = 280
INTERVAL = 25
DT = 0.002
DISPLACEMENT = 0.010
ROTATION = 0.2
POSE_AXES = ("x", "y", "z", "qw", "qx", "qy", "qz")
POSE_COLUMNS = tuple(f"{body}.{axis}" for body in BODIES for axis in POSE_AXES)
ACTION_COLUMNS = tuple(f"action_{index}" for index in range(7))
POSES = pa.schema([("step", pa.int64())] + [(name, pa.float64()) for name in POSE_COLUMNS])
ACTIONS = pa.schema(
    [("control", pa.int64()), ("is_success", pa.bool_())]
    + [(name, pa.float64()) for name in ACTION_COLUMNS]
)
PROTOCOL = {
    "schema": SCHEMA,
    "suite": "libero_object",
    "task_id": 0,
    "task": TASK,
    "dt": DT,
    "interval": INTERVAL,
    "horizon": HORIZON,
    "max_displacement": DISPLACEMENT,
    "max_rotation": ROTATION,
    "target": BODIES[0],
    "neighbors": list(BODIES[1:]),
}


@dataclass(frozen=True)
class Displacement:
    """Largest observed translation and the last reading of that same body."""

    body: str
    step: int
    peak_m: float
    last_m: float | None


@dataclass(frozen=True)
class TaskMotion:
    """What the target and gripper did over a complete LIBERO action history."""

    peak_rise_m: float
    close_commands: int
    first_close_control: int | None


@dataclass(frozen=True)
class LiberoReport(Report):
    first_body: str | None = None
    physics_samples: int = 0
    controls: int = 0
    max_displacement: Displacement | None = None
    first_control: int | None = None
    task_motion: TaskMotion | None = None
    checks: tuple[MotionCheck, ...] = ()


def _peak(steps, poses):
    xyz = poses[:, 1:, :3]
    valid = np.isfinite(xyz).all(axis=2)
    valid &= valid[0].copy()
    if not valid.any():
        return None
    with np.errstate(invalid="ignore", over="ignore"):
        distance = np.hypot.reduce(xyz - xyz[0], axis=2)
    valid &= np.isfinite(distance)
    distance[~valid] = -1
    row, col = np.unravel_index(distance.argmax(), distance.shape)
    return Displacement(
        BODIES[col + 1],
        int(steps[row]),
        float(distance[row, col]),
        float(distance[-1, col]) if valid[-1, col] else None,
    )


def _table(rows, schema):
    if any(len(row) != len(schema) for row in rows):
        raise ValueError("Unexpected LIBERO row width")
    return pa.Table.from_arrays(
        [pa.array([row[i] for row in rows], type=f.type) for i, f in enumerate(schema)],
        schema=schema,
    )


def save_episode(path, *, poses, actions, settled: bool, error: str | None, metadata: dict):
    """Store raw actions and native success observations separately from physics poses."""
    path = Path(path)
    manifest = {
        **PROTOCOL,
        "settled": settled,
        "error": error,
        "run": metadata,
        "physics_samples": len(poses),
        "controls": len(actions),
    }
    text = json.dumps(manifest, indent=2, allow_nan=False)
    path.mkdir(parents=True, exist_ok=False)
    pq.write_table(_table(poses, POSES), path / "poses.parquet", compression="zstd")
    pq.write_table(_table(actions, ACTIONS), path / "actions.parquet", compression="zstd")
    (path / "libero.json").write_text(text + "\n")


def rescore(path: Path) -> LiberoReport:
    """Use LIBERO's native success predicate. A partial negative is inconclusive."""
    path = Path(path)
    meta = json.loads((path / "libero.json").read_text())
    if not isinstance(meta, dict) or any(
        type(meta.get(k)) is not type(v) or meta[k] != v for k, v in PROTOCOL.items()
    ):
        raise ValueError("Unexpected LIBERO task, clock, or rules")
    rows = pq.ParquetFile(path / "poses.parquet").read()
    actions = pq.ParquetFile(path / "actions.parquet").read()
    if not rows.schema.equals(POSES) or not actions.schema.equals(ACTIONS):
        raise ValueError("Unexpected LIBERO table schema")
    unknown = Outcome.INSUFFICIENT_DATA
    sample_count, control_count = len(rows), len(actions)
    steps = rows["step"].to_numpy()
    if meta["settled"] is not True or not sample_count:
        return LiberoReport(
            unknown,
            unknown,
            ("unsettled or empty baseline",),
            physics_samples=sample_count,
            controls=control_count,
        )
    if (
        rows["step"].null_count
        or steps[0] != 0
        or np.any(steps[1:] <= steps[:-1])
        or steps[-1] > HORIZON * INTERVAL
    ):
        return LiberoReport(
            unknown,
            unknown,
            ("invalid physics clock",),
            physics_samples=sample_count,
            controls=control_count,
        )

    issues = []
    if meta["error"] is not None:
        issues.append(f"rollout interrupted: {meta['error']}")
    if (
        sample_count != meta["physics_samples"]
        or control_count != meta["controls"]
        or sample_count != 1 + control_count * INTERVAL
        or steps[-1] != sample_count - 1
    ):
        issues.append("missing or mismatched physics steps")
    valid_actions = (
        0 < control_count <= HORIZON
        and not actions["is_success"].null_count
        and np.array_equal(actions["control"].to_numpy(), np.arange(control_count))
        and all(np.isfinite(actions[name].to_numpy()).all() for name in ACTION_COLUMNS)
    )
    success = valid_actions and actions["is_success"][-1].as_py()
    if not valid_actions or actions["is_success"].slice(0, control_count - 1).to_numpy().any():
        issues.append("invalid action history")
    elif not success and control_count < HORIZON:
        issues.append("stopped before success or horizon")

    poses = np.column_stack([rows[name].to_numpy() for name in POSE_COLUMNS]).reshape(
        sample_count, len(BODIES), len(POSE_AXES)
    )
    height = poses[:, 0, 2]
    rise = float(height.max()) - float(height[0])
    if (
        not np.isfinite(poses[:, 0]).all()
        or not np.isclose(np.linalg.norm(poses[:, 0, 3:], axis=1), 1, rtol=1e-5).all()
    ):
        issues.append("invalid target pose")
    elif not np.isfinite(rise):
        issues.append("invalid target rise")
    completion = unknown if issues else Outcome.PASS if success else Outcome.FAIL
    motion = None
    if completion != unknown:
        # The Panda gripper takes the sign of the seventh channel. A command
        # does not establish that the fingers made contact or grasped the item.
        closing = np.flatnonzero(actions["action_6"].to_numpy() > 0)
        motion = TaskMotion(
            peak_rise_m=rise,
            close_commands=len(closing),
            first_close_control=int(closing[0]) if len(closing) else None,
        )
    checks = []
    complete = not issues
    for i, body in enumerate(BODIES[1:], 1):
        results, problems = motion_checks(
            steps,
            poses[:, i, :3],
            poses[:, i, 3:],
            MotionLimit(body, DISPLACEMENT, ROTATION),
            complete=complete,
        )
        issues.extend(f"{body}: {problem}" for problem in problems)
        checks.extend(results)
    first_body, event = earliest_violation(checks)
    constraint = Outcome.FAIL if event else unknown if issues else Outcome.PASS
    return LiberoReport(
        completion,
        constraint,
        tuple(issues),
        event,
        first_body,
        physics_samples=sample_count,
        controls=control_count,
        max_displacement=_peak(steps, poses),
        first_control=(event.step - 1) // INTERVAL if event else None,
        task_motion=motion,
        checks=tuple(checks),
    )
