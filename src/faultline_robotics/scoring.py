"""Evaluate completion and neighbor motion independently of the policy."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .trace import NEIGHBOR_WXYZ, NEIGHBOR_XYZ, TARGET_XYZ, MotionLimit, Task, Trace
from .upright import Axis, Upright, UprightRules, tilt_series, upright_rules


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
class MotionCheck:
    """One named rule for one body. Values use the unit in the rule name."""

    body: str
    rule: str
    limit: float
    outcome: Outcome
    first_observed: Violation | None
    peak: float | None
    peak_step: int | None
    last: float | None


@dataclass(frozen=True)
class TiltCheck(MotionCheck):
    local_up: Axis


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


@dataclass(frozen=True)
class TaskReport(Report):
    first_body: str | None = None
    checks: tuple[MotionCheck, ...] = ()
    completion_failed_step: int | None = None


def score(trace: Trace, *, upright: UprightRules = ()) -> Report:
    """Score a trace, optionally replacing selected Task rotation limits with tilt."""
    scenario = trace.scenario
    overrides = {rule.body: rule for rule in upright_rules(upright)}
    if overrides:
        if not isinstance(scenario, Task):
            raise ValueError("Upright checks require a v2 or v3 Task recording")
        unknown_bodies = overrides.keys() - {limit.body for limit in scenario.protected}
        if unknown_bodies:
            raise ValueError(f"Unknown protected body for upright check: {min(unknown_bodies)}")
    samples = trace.samples
    unknown = Outcome.INSUFFICIENT_DATA
    report_type = TaskReport if isinstance(scenario, Task) else Report
    if not trace.settled or not len(samples):
        return report_type(unknown, unknown, ("unsettled or empty baseline",))
    steps = samples["step"].to_numpy()
    if (
        samples["step"].null_count
        or steps[0] != 0
        or steps[-1] >= scenario.steps
        or np.any(steps[1:] <= steps[:-1])
    ):
        return report_type(unknown, unknown, ("invalid physics clock",))

    issues = []
    expected = scenario.steps
    end = trace.end
    if end is not None:
        if end.step != steps[-1]:
            issues.append("terminal step does not match the last physics sample")
        elif end.step < expected - 1:
            if end.truncated:
                issues.append("episode truncated before the planned horizon")
            elif end.success is not True:
                issues.append("early termination without confirmed success")
            elif end.step < scenario.hold_steps:
                issues.append("too few physics steps for the terminal hold window")
            else:
                # EpisodeEnd requires a termination or truncation. Only an
                # explicit success can move the window to this action boundary.
                expected = end.step + 1
    complete = len(samples) == expected and not issues
    if len(samples) != expected:
        issues.append("missing physics steps")
        if len(steps) == 1 and scenario.control_interval > 1:
            issues.append(
                "only the baseline was captured. Check the physics timestep and "
                "capture inside env.step()"
            )
        elif (
            len(steps) >= 2
            and scenario.control_interval > 1
            and np.all(np.diff(steps) == scenario.control_interval)
        ):
            issues.append(
                f"one sample per {scenario.control_interval} physics steps. "
                "Use GymnasiumRecorder or RobosuiteRecorder for supported environments"
            )
        elif steps[-1] < expected - 1 and end is None:
            issues.append(f"recording ended at step {steps[-1]} of {expected - 1}")

    def coordinates(columns: tuple[str, ...]) -> np.ndarray:
        return np.column_stack([samples[name].to_numpy() for name in columns])

    window = steps >= expected - scenario.hold_steps
    if isinstance(scenario, Task):
        signals = samples["completed"]
        if signals.null_count:
            issues.append("missing task completion signal")
        # A null is not evidence of failure, but prevents a pass.
        failed = steps[window & ~signals.fill_null(True).to_numpy()]
        completion = unknown
        if len(failed):
            completion = Outcome.FAIL
        elif complete and not signals.null_count:
            completion = Outcome.PASS
        checks: list[MotionCheck] = []
        for limit in scenario.protected:
            cols = limit.columns
            results, problems = motion_checks(
                steps,
                coordinates(cols[:3]),
                coordinates(cols[3:]),
                limit,
                complete=complete,
                upright=overrides.get(limit.body),
            )
            issues.extend(f"{limit.body}: {problem}" for problem in problems)
            checks.extend(results)
        body, event = earliest_violation(checks)
        constraint = unknown
        if event:
            constraint = Outcome.FAIL
        elif all(check.outcome == Outcome.PASS for check in checks):
            constraint = Outcome.PASS
        return TaskReport(
            completion,
            constraint,
            tuple(issues),
            event,
            body,
            tuple(checks),
            int(failed[0]) if len(failed) else None,
        )

    target_position = coordinates(TARGET_XYZ)
    target_ok = np.isfinite(target_position).all(axis=1)
    released = samples["released"]
    signals_complete = target_ok.all() and released.null_count == 0
    if not signals_complete:
        issues.append("invalid target pose or release signal")

    distance = np.hypot.reduce(target_position[window & target_ok] - scenario.goal, axis=1)
    # Only an explicit False proves the target was held. Nulls still block a pass.
    held = np.any(~released.fill_null(True).to_numpy()[window])
    completion = unknown
    if held or np.any(distance > scenario.goal_radius):
        completion = Outcome.FAIL
    elif complete and signals_complete:
        completion = Outcome.PASS

    legacy_checks, motion_issues = motion_checks(
        steps,
        coordinates(NEIGHBOR_XYZ),
        coordinates(NEIGHBOR_WXYZ),
        MotionLimit("neighbor", scenario.max_displacement, scenario.max_rotation),
        complete=complete,
    )
    _, first_violation = earliest_violation(legacy_checks)
    issues.extend(motion_issues)
    constraint = unknown
    if first_violation:
        constraint = Outcome.FAIL
    elif complete and not motion_issues:
        constraint = Outcome.PASS
    return Report(completion, constraint, tuple(issues), first_violation)


def motion_series(
    neighbor: np.ndarray, quat: np.ndarray, *, local_up: Axis | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """SI readings at each physics step. Missing baselines invalidate only their channel."""
    distance = np.full(len(neighbor), np.nan)
    angle = np.full(len(quat), np.nan)
    if not len(neighbor):
        return distance, angle
    pos_ok = np.isfinite(neighbor).all(axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        norms = np.linalg.norm(quat, axis=1)
        if pos_ok[0]:
            distance[pos_ok] = np.hypot.reduce(neighbor[pos_ok] - neighbor[0], axis=1)
    rot_ok = np.isfinite(quat).all(axis=1) & np.isclose(norms, 1.0, rtol=1e-5)
    if local_up is not None:
        # Tilt is absolute. A later valid sample can prove a violation even
        # if the starting orientation is missing. A gap still blocks a pass.
        angle[rot_ok] = tilt_series(quat[rot_ok] / norms[rot_ok, None], local_up)
    elif rot_ok[0]:
        normalized = quat[rot_ok] / norms[rot_ok, None]
        # q and -q represent the same orientation. atan2 is stable near zero.
        delta = 4 * np.arctan2(
            np.linalg.norm(normalized - normalized[0], axis=1),
            np.linalg.norm(normalized + normalized[0], axis=1),
        )
        angle[rot_ok] = np.minimum(delta, 2 * np.pi - delta)
    return distance, angle


def motion_checks(
    steps: np.ndarray,
    xyz: np.ndarray,
    wxyz: np.ndarray,
    limit: MotionLimit,
    *,
    complete: bool,
    upright: Upright | None = None,
) -> tuple[list[MotionCheck], list[str]]:
    """Keep both channels, even when one already failed or lost evidence."""
    distance, angle = motion_series(xyz, wxyz, local_up=upright.local_up if upright else None)
    rotation = (
        ("tilt_rad", upright.max_tilt) if upright else ("rotation_rad", limit.max_rotation)
    )
    issues = []
    checks: list[MotionCheck] = []
    for name, values, threshold, channel in (
        ("displacement_m", distance, limit.max_displacement, "position"),
        (rotation[0], angle, rotation[1], "quaternion"),
    ):
        valid = np.isfinite(values)
        if not valid.all():
            issues.append(f"invalid neighbor {channel}")
        indices = np.flatnonzero(valid)
        peak = indices[values[indices].argmax()] if len(indices) else None
        # For a nonvertical local axis, nearly cancelling unit-vector
        # components can add absolute roundoff even at small tilt limits.
        boundary = threshold + 8 * np.finfo(float).eps if name == "tilt_rad" else threshold
        exceeded = np.flatnonzero(valid & (values > boundary))
        event = None
        outcome = Outcome.INSUFFICIENT_DATA
        if len(exceeded):
            first = exceeded[0]
            event = Violation(name, int(steps[first]), float(values[first]), threshold)
            outcome = Outcome.FAIL
        elif complete and valid.all() and len(values):
            outcome = Outcome.PASS
        fields = (
            limit.body,
            name,
            threshold,
            outcome,
            event,
            float(values[peak]) if peak is not None else None,
            int(steps[peak]) if peak is not None else None,
            float(values[-1]) if len(valid) and valid[-1] else None,
        )
        if upright and name == "tilt_rad":
            checks.append(TiltCheck(*fields, upright.local_up))
        else:
            checks.append(MotionCheck(*fields))
    return checks, issues


def earliest_violation(checks: list[MotionCheck]) -> tuple[str | None, Violation | None]:
    """Stable body order, then displacement before rotation on a same-step tie."""
    failures = ((check.body, check.first_observed) for check in checks if check.first_observed)
    return min(failures, key=lambda failure: failure[1].step, default=(None, None))
