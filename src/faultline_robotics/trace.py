"""Portable v1 recordings. Missing samples stay visible to the scorer."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "faultline.trace/1"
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
    scenario: Scenario
    samples: pa.Table
    settled: bool
    source: str

    def __post_init__(self) -> None:
        if type(self.settled) is not bool or not isinstance(self.source, str):
            raise ValueError("Invalid trace metadata")
        if not self.samples.schema.equals(TABLE):
            raise ValueError("Incompatible states.parquet schema")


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
        def coords(value: Coordinates, size: int) -> list[float | None]:
            if value is None:
                return [None] * size
            if len(value) != size:
                raise ValueError(f"Expected {size} coordinates")
            return [None if x is None else float(x) for x in value]

        if type(step) is not int or step < 0:
            raise ValueError("Step must be a nonnegative integer")
        self._rows.append(
            (
                step,
                released,
                *coords(target_xyz, len(TARGET_XYZ)),
                *coords(neighbor_xyz, len(NEIGHBOR_XYZ)),
                *coords(neighbor_wxyz, len(NEIGHBOR_WXYZ)),
            )
        )

    def finish(self) -> Trace:
        arrays = [
            pa.array([row[i] for row in self._rows], type=field.type)
            for i, field in enumerate(TABLE)
        ]
        return Trace(
            self.scenario, pa.Table.from_arrays(arrays, schema=TABLE), self.settled, self.source
        )


def save(trace: Trace, path: Path) -> None:
    """Never overwrite an existing recording."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    meta = {
        "schema": SCHEMA,
        "source": trace.source,
        "settled": trace.settled,
        "scenario": asdict(trace.scenario),
    }
    pq.write_table(trace.samples, path / "states.parquet", compression="zstd")
    (path / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def load(path: Path) -> Trace:
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        raise ValueError("Unsupported trace schema")
    spec = meta["scenario"]
    if not isinstance(spec, dict) or set(spec) != {f.name for f in fields(Scenario)}:
        raise ValueError("Missing or unrecognized scenario fields")
    return Trace(
        Scenario(**spec),
        pq.ParquetFile(path / "states.parquet").read(),
        meta["settled"],
        meta["source"],
    )
