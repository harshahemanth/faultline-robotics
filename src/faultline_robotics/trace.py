"""Portable recordings. Missing samples stay visible to the scorer."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "faultline.trace/1"
TASK_SCHEMA = "faultline.trace/2"
TARGET_XYZ = ("target_x", "target_y", "target_z")
NEIGHBOR_XYZ = ("neighbor_x", "neighbor_y", "neighbor_z")
NEIGHBOR_WXYZ = ("neighbor_qw", "neighbor_qx", "neighbor_qy", "neighbor_qz")
POSE_COLUMNS = TARGET_XYZ + NEIGHBOR_XYZ + NEIGHBOR_WXYZ
TABLE = pa.schema(
    [
        ("step", pa.int64()),
        ("released", pa.bool_()),
        *((name, pa.float64()) for name in POSE_COLUMNS),
    ]
)
COLUMNS = TABLE.names
Coordinates = Sequence[float | None] | np.ndarray | None
Pose = tuple[Coordinates, Coordinates]


def _name(value: str) -> None:
    if (
        not isinstance(value, str)
        or not value.isprintable()
        or value.strip() != value
        or not 1 <= len(value) <= 128
    ):
        raise ValueError("Use a nonempty, printable identifier of up to 128 characters")


@dataclass(frozen=True)
class MotionLimit:
    """Maximum translation in metres and rotation in radians from step zero."""

    body: str
    max_displacement: float = 0.01
    max_rotation: float = 0.2

    def __post_init__(self) -> None:
        _name(self.body)
        for key in ("max_displacement", "max_rotation"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Expected a finite positive {key} for {self.body}")
            object.__setattr__(self, key, float(value))
        if self.max_rotation > math.pi:
            raise ValueError("Maximum rotation cannot exceed pi radians")

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(f"{self.body}.{axis}" for axis in ("x", "y", "z", "qw", "qx", "qy", "qz"))


@dataclass(frozen=True)
class Task:
    """A named simulator success signal and independent limits on protected bodies."""

    steps: int
    completion_id: str
    protected: tuple[MotionLimit, ...]
    dt: float = 0.002
    control_interval: int = 20
    hold_steps: int = 1

    def __post_init__(self) -> None:
        _name(self.completion_id)
        for n in (self.steps, self.control_interval, self.hold_steps):
            if type(n) is not int or n < 1:
                raise ValueError("Step counts must be positive integers")
        if self.steps <= self.hold_steps:
            raise ValueError("Need a baseline plus a complete hold window")
        if type(self.dt) not in (int, float) or not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Expected a positive finite timestep")
        object.__setattr__(self, "dt", float(self.dt))
        if (
            not isinstance(self.protected, tuple | list)
            or not self.protected
            or not all(isinstance(rule, MotionLimit) for rule in self.protected)
        ):
            raise ValueError("Provide at least one MotionLimit in protected")
        if len({rule.body for rule in self.protected}) != len(self.protected):
            raise ValueError("Each protected body must have a unique name")
        # Input order must not affect identity, tie-breaking or column interpretation.
        ordered = tuple(sorted(self.protected, key=lambda rule: rule.body))
        object.__setattr__(self, "protected", ordered)

    @property
    def schema(self) -> pa.Schema:
        return pa.schema(
            [
                ("step", pa.int64()),
                ("completed", pa.bool_()),
                *((col, pa.float64()) for limit in self.protected for col in limit.columns),
            ]
        )


@dataclass(frozen=True)
class Scenario:
    """SI units. The first recorded step is a settled reference pose."""

    steps: int
    goal: tuple[float, float, float]
    dt: float = 0.002
    control_interval: int = 20
    hold_steps: int = 10
    goal_radius: float = 0.02
    max_displacement: float = 0.01
    max_rotation: float = 0.2
    target: str = "target"
    neighbor: str = "neighbor"

    def __post_init__(self) -> None:
        for n in (self.steps, self.control_interval, self.hold_steps):
            if type(n) is not int or n < 1:
                raise ValueError("Step counts must be positive integers")
        if self.steps <= self.hold_steps:
            raise ValueError("Need a baseline plus a complete hold window")
        if not isinstance(self.goal, tuple | list) or len(self.goal) != 3:
            raise ValueError("Expected a three-coordinate goal")
        object.__setattr__(self, "goal", tuple(self.goal))
        limits = (self.dt, self.goal_radius, self.max_displacement, self.max_rotation)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (*self.goal, *limits)):
            raise ValueError("Expected finite numeric coordinates and thresholds")
        if min(limits) <= 0 or self.max_rotation > math.pi:
            raise ValueError("Invalid timestep or tolerance")
        if (
            not all(isinstance(b, str) and b.strip() for b in (self.target, self.neighbor))
            or self.target == self.neighbor
        ):
            raise ValueError("Expected distinct body names")


@dataclass(frozen=True)
class Trace:
    scenario: Scenario | Task
    samples: pa.Table
    settled: bool
    source: str

    def __post_init__(self) -> None:
        if type(self.settled) is not bool or not isinstance(self.source, str):
            raise ValueError("Invalid trace metadata")
        schema = self.scenario.schema if isinstance(self.scenario, Task) else TABLE
        if not self.samples.schema.equals(schema):
            raise ValueError("Incompatible states.parquet schema")


def _coords(value: Coordinates, size: int) -> list[float | None]:
    if value is None:
        return [None] * size
    if len(value) != size:
        raise ValueError(f"Expected {size} coordinates")
    return [None if x is None else float(x) for x in value]


class TaskRecorder:
    """Copy a success bit and world (xyz, wxyz) pairs at each physics step."""

    def __init__(self, scenario: Task, *, settled: bool, source: str) -> None:
        self.scenario = scenario
        self.settled = settled
        self.source = source
        self._names = tuple(rule.body for rule in scenario.protected)
        self._rows: list[tuple[int | bool | float | None, ...]] = []

    def capture(
        self, step: int, *, completed: bool | np.bool_ | None, poses: Mapping[str, Pose | None]
    ) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("Step must be a nonnegative integer")
        if completed is not None and not isinstance(completed, bool | np.bool_):
            raise ValueError("completed must be a boolean or None")
        if extra := poses.keys() - self._names:
            raise ValueError(f"Unexpected protected bodies: {sorted(extra)}")
        values: list[float | None] = []
        for name in self._names:
            pose = poses.get(name)
            xyz, wxyz = (None, None) if pose is None else pose
            values.extend(_coords(xyz, 3))
            values.extend(_coords(wxyz, 4))
        self._rows.append((step, None if completed is None else bool(completed), *values))

    def finish(self) -> Trace:
        return _finish(
            self.scenario, self._rows, self.scenario.schema, self.settled, self.source
        )


def _finish(
    scenario: Scenario | Task,
    rows: list[tuple[int | bool | float | None, ...]],
    schema: pa.Schema,
    settled: bool,
    source: str,
) -> Trace:
    arrays = [
        pa.array([row[i] for row in rows], type=field.type) for i, field in enumerate(schema)
    ]
    return Trace(scenario, pa.Table.from_arrays(arrays, schema=schema), settled, source)


class Recorder:
    """Call once at the baseline and once after each physics integration."""

    def __init__(self, scenario: Scenario, *, settled: bool, source: str) -> None:
        self.scenario = scenario
        self.settled = settled
        self.source = source
        self._rows: list[tuple[int | bool | float | None, ...]] = []

    def capture(
        self,
        step: int,
        *,
        target_xyz: Coordinates,
        released: bool | None,
        neighbor_xyz: Coordinates,
        neighbor_wxyz: Coordinates,
    ) -> None:
        # Copy immediately. Simulator arrays often point to mutable state.
        if type(step) is not int or step < 0:
            raise ValueError("Step must be a nonnegative integer")
        self._rows.append(
            (
                step,
                released,
                *_coords(target_xyz, len(TARGET_XYZ)),
                *_coords(neighbor_xyz, len(NEIGHBOR_XYZ)),
                *_coords(neighbor_wxyz, len(NEIGHBOR_WXYZ)),
            )
        )

    def finish(self) -> Trace:
        return _finish(self.scenario, self._rows, TABLE, self.settled, self.source)


def save(trace: Trace, path: Path) -> None:
    """Never overwrite an existing recording."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    meta = {
        "schema": TASK_SCHEMA if isinstance(trace.scenario, Task) else SCHEMA,
        "source": trace.source,
        "settled": trace.settled,
        "scenario": asdict(trace.scenario),
    }
    pq.write_table(trace.samples, path / "states.parquet", compression="zstd")
    (path / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def load(path: Path) -> Trace:
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if not isinstance(meta, dict) or meta.get("schema") not in (SCHEMA, TASK_SCHEMA):
        raise ValueError("Unsupported trace schema")
    spec = meta["scenario"]
    multi = meta["schema"] == TASK_SCHEMA
    expected = fields(Task) if multi else fields(Scenario)
    if not isinstance(spec, dict) or set(spec) != {f.name for f in expected}:
        raise ValueError("Missing or unrecognized scenario fields")
    scenario: Scenario | Task
    if multi:
        limits = spec["protected"]
        names = {field.name for field in fields(MotionLimit)}
        if not isinstance(limits, list) or not all(
            isinstance(entry, dict) and set(entry) == names for entry in limits
        ):
            raise ValueError("Missing or unrecognized motion limits")
        spec["protected"] = tuple(MotionLimit(**entry) for entry in limits)
        scenario = Task(**spec)
    else:
        scenario = Scenario(**spec)
    samples = pq.ParquetFile(path / "states.parquet").read()
    if isinstance(scenario, Task):
        schema = scenario.schema
        # Match by name, never by the order chosen by a Parquet writer.
        if len(samples.column_names) != len(set(samples.column_names)) or set(
            samples.column_names
        ) != set(schema.names):
            raise ValueError("Incompatible states.parquet schema")
        samples = samples.select(schema.names)
        if any(not field.nullable for field in samples.schema):
            # Some producers mark complete columns required. Widen nullability
            # without casting any of the original Arrow types or values.
            samples = pa.Table.from_arrays(samples.columns, names=schema.names)
    return Trace(scenario, samples, meta["settled"], meta["source"])
