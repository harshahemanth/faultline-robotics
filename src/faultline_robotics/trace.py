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
RULE_SCHEMA = "faultline.trace/5"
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
Reading = bool | np.bool_ | int | float | np.integer | np.floating | None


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


def _rule_number(value: Reading, name: str) -> float:
    """Converting a measurement or its limit must not hide a crossing."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ValueError(f"{name} expects a numeric value")
    # NumPy can promote an integer to float during an equality comparison.
    if isinstance(value, np.integer):
        value = int(value)
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} is outside the float64 range") from error
    if math.isfinite(number) and value != number:
        raise ValueError(f"{name} cannot be represented exactly as float64")
    return number


@dataclass(frozen=True)
class Rule:
    """A named, versioned predicate or an inclusive upper limit in declared units.

    Only the definition and per-step readings travel with the recording.
    A producer evaluates its own trusted Python code when capturing samples.
    """

    name: str
    version: str
    max_value: float | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        _name(self.name)
        _name(self.version)
        if self.max_value is None:
            if self.unit is not None:
                raise ValueError("A predicate accepts boolean readings and has no unit")
        else:
            limit = _rule_number(self.max_value, self.name)
            if not math.isfinite(limit):
                raise ValueError("Expected a finite maximum")
            if self.unit is None:
                raise ValueError("Specify the unit of the maximum and its readings")
            _name(self.unit)
            object.__setattr__(self, "max_value", limit)

    @property
    def column(self) -> str:
        # This suffix is distinct from all seven named pose columns.
        return f"{self.name}.reading"

    def sample(self, value: Reading) -> bool | float | None:
        if value is None:
            return None
        if self.max_value is None:
            if not isinstance(value, bool | np.bool_):
                raise ValueError(f"{self.name} expects a boolean or None")
            return bool(value)
        number = _rule_number(value, self.name)
        return number if math.isfinite(number) else None


@dataclass(frozen=True)
class Task:
    """A named simulator success signal and independent per-step constraints."""

    steps: int
    completion_id: str
    protected: tuple[MotionLimit, ...] = ()
    dt: float = 0.002
    control_interval: int = 20
    hold_steps: int = 1
    early_success_key: str | None = None
    stop_on_success: bool = False
    rules: tuple[Rule, ...] = ()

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
        if not isinstance(self.rules, tuple | list) or not all(
            isinstance(rule, Rule) for rule in self.rules
        ):
            raise ValueError("Provide Rule definitions in rules")
        if len({rule.name for rule in self.rules}) != len(self.rules):
            raise ValueError("Each custom rule must have a unique name")
        object.__setattr__(self, "rules", tuple(sorted(self.rules, key=lambda rule: rule.name)))
        if not isinstance(self.protected, tuple | list) or not all(
            isinstance(rule, MotionLimit) for rule in self.protected
        ):
            raise ValueError("Provide MotionLimit definitions in protected")
        if not self.protected and not self.rules:
            raise ValueError("Provide at least one MotionLimit in protected or a custom Rule")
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
                *(
                    (r.column, pa.bool_() if r.max_value is None else pa.float64())
                    for r in self.rules
                ),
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


# Wire contracts are fixed independently of optional fields added to Task.
_TASK_FIELDS = {"steps", "completion_id", "protected", "dt", "control_interval", "hold_steps"}
_SCENARIO_FIELDS = {
    SCHEMA: {field.name for field in fields(Scenario)},
    TASK_SCHEMA: _TASK_FIELDS,
    TERMINAL_SCHEMA: _TASK_FIELDS | {"early_success_key"},
    FIRST_SUCCESS_SCHEMA: _TASK_FIELDS | {"stop_on_success"},
    RULE_SCHEMA: _TASK_FIELDS | {"rules", "early_success_key", "stop_on_success"},
}
_WITH_END = (TERMINAL_SCHEMA, RULE_SCHEMA)


def _write_schema(scenario: Task | Scenario) -> str:
    """Select a format for a new recording. Readers use only the manifest label."""
    if isinstance(scenario, Scenario):
        return SCHEMA
    if scenario.rules:
        return RULE_SCHEMA
    if scenario.stop_on_success:
        return FIRST_SUCCESS_SCHEMA
    if scenario.early_success_key is not None:
        return TERMINAL_SCHEMA
    return TASK_SCHEMA


def scenario_spec(scenario: Task | Scenario) -> dict:
    """Keep the original field order, manifests and comparison identities stable."""
    names = _SCENARIO_FIELDS[_write_schema(scenario)]
    return {key: value for key, value in asdict(scenario).items() if key in names}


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


def _settled_flag(value: bool | np.bool_) -> bool:
    """Normalize simulator comparisons at capture time, never while loading a trace."""
    if not isinstance(value, bool | np.bool_):
        raise ValueError("settled must be one boolean from your start check (bool or np.bool_)")
    return bool(value)


class TaskRecorder:
    """Copy success, world poses and named rule readings at each physics step."""

    def __init__(self, scenario: Task, *, settled: bool | np.bool_, source: str) -> None:
        self.scenario = scenario
        self.settled = _settled_flag(settled)
        self.source = source
        self._names = tuple(rule.body for rule in scenario.protected)
        self._success_step: int | None = None
        self._streak = 0
        self._rules = tuple(rule.name for rule in scenario.rules)
        self._rows: list[tuple[int | bool | float | None, ...]] = []

    @property
    def success_step(self) -> int | None:
        """First qualified control boundary for a stop_on_success Task."""
        return self._success_step

    def capture(
        self,
        step: int,
        *,
        completed: bool | np.bool_ | None,
        poses: Mapping[str, Pose | None] | None = None,
        readings: Mapping[str, Reading] | None = None,
    ) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("Step must be a nonnegative integer")
        if completed is not None and not isinstance(completed, bool | np.bool_):
            raise ValueError("completed must be a boolean or None")
        if poses is None:
            poses = {}
        if readings is None:
            readings = {}
        if extra := readings.keys() - self._rules:
            raise ValueError(f"Unexpected rule readings: {sorted(extra)}")
        if extra := poses.keys() - self._names:
            raise ValueError(f"Unexpected protected bodies: {sorted(extra)}")
        values: list[float | None] = []
        for name in self._names:
            pose = poses.get(name)
            xyz, wxyz = (None, None) if pose is None else pose
            values.extend(_coords(xyz, 3))
            values.extend(_coords(wxyz, 4))
        values.extend(rule.sample(readings.get(rule.name)) for rule in self.scenario.rules)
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

    def __init__(self, scenario: Scenario, *, settled: bool | np.bool_, source: str) -> None:
        self.scenario = scenario
        self.settled = _settled_flag(settled)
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
    schema = _write_schema(trace.scenario)
    meta = {
        "schema": schema,
        "source": trace.source,
        "settled": trace.settled,
        "scenario": scenario_spec(trace.scenario),
    }
    if schema in _WITH_END:
        meta["end"] = asdict(trace.end) if trace.end else None
    pq.write_table(trace.samples, path / "states.parquet", compression="zstd")
    (path / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # The default JSON decoder would silently keep the last of two schema labels.
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field in trace manifest")
    return obj


def _read_scenario(label: str, spec: dict) -> Scenario | Task:
    if set(spec) != _SCENARIO_FIELDS[label]:
        raise ValueError(f"Scenario fields do not match {label}")
    if label == SCHEMA:
        return Scenario(**spec)
    if label == FIRST_SUCCESS_SCHEMA and spec["stop_on_success"] is not True:
        raise ValueError(f"{label} requires stop_on_success to be true")
    if label == TERMINAL_SCHEMA and spec["early_success_key"] is None:
        raise ValueError(f"{label} requires an early_success_key")
    if label == RULE_SCHEMA:
        entries = spec["rules"]
        rule_fields = {f.name for f in fields(Rule)}
        if (
            not isinstance(entries, list)
            or not entries
            or not all(
                isinstance(entry, dict) and set(entry) == rule_fields for entry in entries
            )
        ):
            raise ValueError(f"{label} requires a nonempty list of rule definitions")
        spec["rules"] = tuple(Rule(**entry) for entry in entries)
    limits = spec["protected"]
    names = {field.name for field in fields(MotionLimit)}
    if not isinstance(limits, list) or not all(
        isinstance(entry, dict) and set(entry) == names for entry in limits
    ):
        raise ValueError("Missing or unrecognized motion limits")
    spec["protected"] = tuple(MotionLimit(**entry) for entry in limits)
    return Task(**spec)


def load(path: Path) -> Trace:
    """Validate the declared contract before reading any samples. Never retry another format."""
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text(), object_pairs_hook=_unique_fields)
    label = meta.get("schema") if isinstance(meta, dict) else None
    if not isinstance(label, str) or label not in _SCENARIO_FIELDS:
        raise ValueError("Unsupported trace schema")
    spec = meta.get("scenario")
    if not isinstance(spec, dict):
        raise ValueError(f"Missing or invalid scenario for {label}")
    if label == FIRST_SUCCESS_SCHEMA and "rules" in spec:
        raise ValueError(
            f"{label} is reserved for first-success tasks without custom checks. "
            f"Re-record custom checks as {RULE_SCHEMA}. Do not relabel the original."
        )
    expected = {"schema", "source", "settled", "scenario"}
    if label in _WITH_END:
        expected.add("end")
    if set(meta) != expected:
        raise ValueError(f"Manifest fields do not match {label}")
    scenario = _read_scenario(label, spec)
    end = None
    if label in _WITH_END and meta["end"] is not None:
        if not isinstance(meta["end"], dict) or set(meta["end"]) != {
            f.name for f in fields(EpisodeEnd)
        }:
            raise ValueError("Invalid episode end fields")
        end = EpisodeEnd(**meta["end"])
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
