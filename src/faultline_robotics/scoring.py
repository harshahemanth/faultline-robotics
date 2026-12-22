"""Evaluate completion and neighbor motion independently of the policy."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .trace import NEIGHBOR_WXYZ, NEIGHBOR_XYZ, TARGET_XYZ, Trace


class Outcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class Violation:
    rule: str
    step: int
    value: float
    limit: float


@dataclass(frozen=True)
class Report:
    completion: Outcome
    constraint: Outcome
    issues: tuple[str, ...]
    first_observed: Violation | None = None

    @property
    def verdict(self) -> Outcome:
        axes = (self.completion, self.constraint)
        if Outcome.FAIL in axes:
            return Outcome.FAIL
        if self.issues or Outcome.INSUFFICIENT_DATA in axes:
            return Outcome.INSUFFICIENT_DATA
        return Outcome.PASS


def score(trace: Trace) -> Report:
    scenario = trace.scenario
    samples = trace.samples
    unknown = Outcome.INSUFFICIENT_DATA
    if not trace.settled or not len(samples):
        return Report(unknown, unknown, ("unsettled or empty baseline",))
    steps = samples["step"].to_numpy()
    if (
        samples["step"].null_count
        or steps[0] != 0
        or steps[-1] >= scenario.steps
        or np.any(steps[1:] <= steps[:-1])
    ):
        return Report(unknown, unknown, ("invalid physics clock",))

    issues = []
    complete = len(samples) == scenario.steps
    if not complete:
        issues.append("missing physics steps")

    def coordinates(columns: tuple[str, ...]) -> np.ndarray:
        return np.column_stack([samples[name].to_numpy() for name in columns])

    target_position = coordinates(TARGET_XYZ)
    target_ok = np.isfinite(target_position).all(axis=1)
    released = samples["released"]
    signals_complete = target_ok.all() and released.null_count == 0
    if not signals_complete:
        issues.append("invalid target pose or release signal")

    # A truncated trace must not shift the planned hold window earlier.
    window = steps >= scenario.steps - scenario.hold_steps
    distance = np.hypot.reduce(target_position[window & target_ok] - scenario.goal, axis=1)
    # Only an explicit False proves the target was held. Nulls still block a pass.
    held = np.any(~released.fill_null(True).to_numpy()[window])
    completion = unknown
    if held or np.any(distance > scenario.goal_radius):
        completion = Outcome.FAIL
    elif complete and signals_complete:
        completion = Outcome.PASS

    first_violation, motion_issues = neighbor_motion(
        steps,
        coordinates(NEIGHBOR_XYZ),
        coordinates(NEIGHBOR_WXYZ),
        scenario.max_displacement,
        scenario.max_rotation,
    )
    issues.extend(motion_issues)
    constraint = unknown
    if first_violation:
        constraint = Outcome.FAIL
    elif complete and not motion_issues:
        constraint = Outcome.PASS
    return Report(completion, constraint, tuple(issues), first_violation)


def neighbor_motion(
    steps: np.ndarray,
    neighbor: np.ndarray,
    quat: np.ndarray,
    max_displacement: float,
    max_rotation: float,
) -> tuple[Violation | None, list[str]]:
    """Evaluate one body's world poses on an already validated physics clock."""
    issues = []
    pos_ok = np.isfinite(neighbor).all(axis=1)
    norms = np.linalg.norm(quat, axis=1)
    rot_ok = np.isfinite(quat).all(axis=1) & np.isclose(norms, 1.0, rtol=1e-5)
    if not pos_ok.all():
        issues.append("invalid neighbor position")
    if not rot_ok.all():
        issues.append("invalid neighbor quaternion")

    # A valid violation in either channel stands even if another sample is missing.
    violations: list[Violation] = []

    def check(rule: str, valid: np.ndarray, values: np.ndarray, limit: float) -> None:
        indices = np.flatnonzero(valid)
        exceeded = np.flatnonzero(values > limit)
        if exceeded.size:
            first = exceeded[0]
            step = int(steps[indices[first]])
            violations.append(Violation(rule, step, float(values[first]), limit))

    if pos_ok[0]:
        distance = np.hypot.reduce(neighbor[pos_ok] - neighbor[0], axis=1)
        check("displacement_m", pos_ok, distance, max_displacement)
    if rot_ok[0]:
        normalized = quat[rot_ok] / norms[rot_ok, None]
        # q and -q represent the same orientation. atan2 is stable near zero.
        angle = 4 * np.arctan2(
            np.linalg.norm(normalized - normalized[0], axis=1),
            np.linalg.norm(normalized + normalized[0], axis=1),
        )
        check("rotation_rad", rot_ok, np.minimum(angle, 2 * np.pi - angle), max_rotation)

    # Displacement is checked first, so it wins ties on the same physics step.
    earliest = min(violations, key=lambda violation: violation.step, default=None)
    return earliest, issues
