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
TERMINAL_SCHEMA = "faultline.trace/3"
FIRST_SUCCESS_SCHEMA = "faultline.trace/4"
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
    early_success_key: str | None = None
    stop_on_success: bool = False

    def __post_init__(self) -> None:
        _name(self.completion_id)
        for n in (self.steps, self.control_interval, self.hold_steps):
            if type(n) is not int or n < 1:
                raise ValueError("Step counts must be positive integers")
        if self.steps <= self.hold_steps:
            raise ValueError("Need a baseline plus a complete hold window")
        if type(self.stop_on_success) is not bool:
            raise ValueError("Expected a boolean stop_on_success")
        if self.stop_on_success:
            if self.early_success_key is not None:
                raise ValueError("Choose a live first-success task or a native terminal task")
            if (self.steps - 1) % self.control_interval:
                raise ValueError("A first-success task must end on a control boundary")
        if self.early_success_key is not None:
            _name(self.early_success_key)
            if (self.steps - 1) % self.control_interval:
                raise ValueError("A terminal task must end on a control boundary")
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


def scenario_spec(scenario: Task | Scenario) -> dict:
    """Keep the original v1/v2/v3 manifests and comparison identities stable."""
    spec = asdict(scenario)
    if isinstance(scenario, Task) and scenario.early_success_key is None:
        del spec["early_success_key"]
    if isinstance(scenario, Task) and not scenario.stop_on_success:
        del spec["stop_on_success"]
    return spec


@dataclass(frozen=True)
class EpisodeEnd:
    """Native transition evidence, independent of the per-step completion check."""

    step: int
    terminated: bool
    truncated: bool
    success: bool | None

    def __post_init__(self) -> None:
        if type(self.step) is not int or self.step < 1:
            raise ValueError("Expected a positive terminal physics step")
        if type(self.terminated) is not bool or type(self.truncated) is not bool:
            raise ValueError("Episode end flags must be boolean")
        if not (self.terminated or self.truncated):
            raise ValueError("Expected a terminal or truncated transition")
        if self.success is not None and type(self.success) is not bool:
            raise ValueError("Expected a boolean success flag or null")


@dataclass(frozen=True)
class Trace:
    scenario: Scenario | Task
    samples: pa.Table
    settled: bool
    source: str
    end: EpisodeEnd | None = None

    def __post_init__(self) -> None:
        if type(self.settled) is not bool or not isinstance(self.source, str):
            raise ValueError("Invalid trace metadata")
        if self.end is not None and (
            not isinstance(self.end, EpisodeEnd)
            or not isinstance(self.scenario, Task)
            or self.scenario.early_success_key is None
            or self.end.step >= self.scenario.steps
            or self.end.step % self.scenario.control_interval
        ):
            raise ValueError("Episode end must match a terminal task control boundary")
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
        self._success_step: int | None = None
        self._streak = 0
        self._rows: list[tuple[int | bool | float | None, ...]] = []

    @property
    def success_step(self) -> int | None:
        """First qualified control boundary for a stop_on_success Task."""
        return self._success_step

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
        if self.scenario.stop_on_success and self._success_step is None:
            self._streak = self._streak + 1 if step and completed else 0
            if (
                self._streak >= self.scenario.hold_steps
                and step % self.scenario.control_interval == 0
            ):
                self._success_step = step

    def finish(self, *, end: EpisodeEnd | None = None) -> Trace:
        return _finish(
            self.scenario, self._rows, self.scenario.schema, self.settled, self.source, end
        )


def _finish(
    scenario: Scenario | Task,
    rows: list[tuple[int | bool | float | None, ...]],
    schema: pa.Schema,
    settled: bool,
    source: str,
    end: EpisodeEnd | None = None,
) -> Trace:
    arrays = [
        pa.array([row[i] for row in rows], type=field.type) for i, field in enumerate(schema)
    ]
    return Trace(scenario, pa.Table.from_arrays(arrays, schema=schema), settled, source, end)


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
        "scenario": scenario_spec(trace.scenario),
    }
    if isinstance(trace.scenario, Task) and trace.scenario.early_success_key is not None:
        meta["schema"] = TERMINAL_SCHEMA
        meta["end"] = asdict(trace.end) if trace.end else None
    if isinstance(trace.scenario, Task) and trace.scenario.stop_on_success:
        meta["schema"] = FIRST_SUCCESS_SCHEMA
    pq.write_table(trace.samples, path / "states.parquet", compression="zstd")
    (path / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def load(path: Path) -> Trace:
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if not isinstance(meta, dict) or meta.get("schema") not in (
        SCHEMA,
        TASK_SCHEMA,
        TERMINAL_SCHEMA,
        FIRST_SUCCESS_SCHEMA,
    ):
        raise ValueError("Unsupported trace schema")
    spec = meta.get("scenario")
    multi = meta["schema"] != SCHEMA
    terminal = meta["schema"] == TERMINAL_SCHEMA
    first_success = meta["schema"] == FIRST_SUCCESS_SCHEMA
    expected = {f.name for f in fields(Task if multi else Scenario)}
    if not terminal:
        expected.discard("early_success_key")
    if not first_success:
        expected.discard("stop_on_success")
    if not isinstance(spec, dict) or set(spec) != expected:
        raise ValueError("Missing or unrecognized scenario fields")
    if first_success and spec["stop_on_success"] is not True:
        raise ValueError("First-success task requires stop_on_success")
    end = None
    if terminal:
        if "end" not in meta or spec["early_success_key"] is None:
            raise ValueError("Missing terminal task metadata")
        if meta["end"] is not None:
            if not isinstance(meta["end"], dict) or set(meta["end"]) != {
                f.name for f in fields(EpisodeEnd)
            }:
                raise ValueError("Invalid episode end fields")
            end = EpisodeEnd(**meta["end"])
    elif "end" in meta:
        raise ValueError("Episode end requires a terminal task")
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
    return Trace(scenario, samples, meta["settled"], meta["source"], end)
