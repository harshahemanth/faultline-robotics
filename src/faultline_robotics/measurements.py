"""Declarative MuJoCo measurements. Scoring still uses ordinary trace v5 Rules."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np

from .trace import Reading, Rule, _name, _rule_number

if TYPE_CHECKING:
    import mujoco as mj

# The recipe is part of the existing rule identity. Only a live recorder
# interprets this prefix. Offline readers just compare and score saved values.
_PREFIX = "faultline.mj/1:"
Reader = Callable[["mj.MjData"], Reading]


def is_measurement_version(version: str) -> bool:
    """The full definition stays in the trace and comparison JSON."""
    return version.startswith(_PREFIX)


def _version(*parts: str | float | None) -> str:
    return _PREFIX + json.dumps(
        parts, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _limit(value: float, label: str) -> float:
    number = _rule_number(value, label)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and nonnegative")
    return number


def max_contact_force(
    body: str,
    other: str | None = None,
    *,
    newtons: float,
    aggregation: Literal["sum", "max"] = "sum",
) -> Rule:
    """Limit the sum or largest normal force across a pair at each physics step.

    A body includes its descendants. "world" means only world-attached geoms.
    Omit other for all contacts with bodies outside the first group.
    """
    _name(body)
    if aggregation not in ("sum", "max"):
        raise ValueError("Use aggregation='sum' or 'max' for contact force")
    if other is not None:
        _name(other)
        if body == other:
            raise ValueError("Specify two distinct contact bodies")
        body, other = sorted((body, other))
    pair = f"{body} / {other}" if other is not None else body
    return Rule(
        f"Normal force ({aggregation}) · {pair}",
        _version("normal", aggregation, body, other),
        _limit(newtons, "newtons"),
        "N",
    )


def max_joint_speed(
    joint: str, *, rad_s: float | None = None, m_s: float | None = None
) -> Rule:
    """Limit absolute hinge speed in rad/s or slide speed in m/s."""
    _name(joint)
    if (rad_s is None) == (m_s is None):
        raise ValueError("Supply exactly one of rad_s (hinge) or m_s (slide)")
    unit, speed = ("rad/s", rad_s) if rad_s is not None else ("m/s", m_s)
    assert speed is not None
    return Rule(f"Speed · {joint}", _version("speed", joint), _limit(speed, unit), unit)


def joint_position_limit(
    joint: str,
    *,
    radians: tuple[float, float] | None = None,
    meters: tuple[float, float] | None = None,
) -> Rule:
    """Limit a hinge or slide to an inclusive range. Record distance outside it."""
    _name(joint)
    if (radians is None) == (meters is None):
        raise ValueError("Supply exactly one of radians (hinge) or meters (slide)")
    unit, bounds = ("rad", radians) if radians is not None else ("m", meters)
    if not isinstance(bounds, tuple | list) or len(bounds) != 2:
        raise ValueError("Expected a (lower, upper) position range")
    low, high = (_rule_number(value, joint) for value in bounds)
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError("Position bounds must be finite with lower <= upper")
    return Rule(
        f"Distance outside [{low}, {high}] {unit} · {joint}",
        _version("position", joint, low, high),
        0.0,
        unit,
    )


def _joint_reader(
    model: mj.MjModel, joint: str, angular: bool, bounds: tuple[float, float] | None = None
) -> Reader:
    import mujoco as mj

    index = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, joint)
    if index < 0:
        raise ValueError(f"Unknown MuJoCo joint {joint!r}")
    kind = model.jnt_type[index]
    expected = mj.mjtJoint.mjJNT_HINGE if angular else mj.mjtJoint.mjJNT_SLIDE
    if int(kind) != int(expected):
        raise ValueError(
            f"Joint {joint!r} must be a hinge for radians or a slide for meters. "
            "Ball and free joints need a custom Rule."
        )
    if bounds is None:
        velocity = int(model.jnt_dofadr[index])
        return lambda data: abs(float(data.qvel[velocity]))
    position = int(model.jnt_qposadr[index])
    low, high = bounds

    def outside(data: mj.MjData) -> float:
        value = float(data.qpos[position])
        return max(low - value, value - high, 0.0)

    return outside


def _geoms(model: mj.MjModel, name: str) -> frozenset[int]:
    import mujoco as mj

    root = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
    if root < 0:
        raise ValueError(f"Unknown MuJoCo contact body {name!r}")
    bodies = {root}
    if root != 0:
        # MuJoCo orders parents before children. Include fingers under a gripper.
        for child in range(root + 1, model.nbody):
            if model.body_parentid[child] in bodies:
                bodies.add(child)
    geoms = frozenset(i for i, body in enumerate(model.geom_bodyid) if body in bodies)
    if not geoms:
        raise ValueError(f"Contact body {name!r} has no geoms in its subtree")
    return geoms


def _force_reader(model: mj.MjModel, body: str, other: str | None, aggregation: str) -> Reader:
    import mujoco as mj

    first = _geoms(model, body)
    second = (
        _geoms(model, other) if other is not None else frozenset(range(model.ngeom)) - first
    )
    if first & second or not second:
        raise ValueError("Contact groups must be nonempty and must not overlap")
    if model.nflex:
        raise ValueError("Use a custom Rule for models with flexible contact elements")
    disabled = int(mj.mjtDisableBit.mjDSBL_CONTACT) | int(mj.mjtDisableBit.mjDSBL_CONSTRAINT)
    wrench = np.empty(6)

    def measure(data: mj.MjData) -> float:
        if model.opt.disableflags & disabled:
            raise RuntimeError(
                "Cannot measure normal force with contacts or constraints disabled"
            )
        forces = []
        for index, contact in enumerate(data.contact):
            a, b = contact.geom
            if (a in first and b in second) or (b in first and a in second):
                mj.mj_contactForce(model, data, index, wrench)
                normal = float(wrench[0])
                if not math.isfinite(normal) or normal < 0:
                    raise RuntimeError("Invalid MuJoCo normal force")
                forces.append(normal)
        return math.fsum(forces) if aggregation == "sum" else max(forces, default=0.0)

    return measure


def bind_measurement(model: mj.MjModel, rule: Rule) -> Reader | None:
    """Bind only canonical, explicitly versioned definitions to this live model."""
    if not is_measurement_version(rule.version):
        return None
    invalid = ValueError(f"Invalid built-in measurement for {rule.name!r}")
    if rule.max_value is None:
        raise invalid
    match json.loads(rule.version[len(_PREFIX) :]):
        case ["normal", aggregation, body, other]:
            if rule != max_contact_force(
                body, other, newtons=rule.max_value, aggregation=aggregation
            ):
                raise invalid
            return _force_reader(model, body, other, aggregation)
        case ["speed", joint]:
            angular = rule.unit == "rad/s"
            params = {"rad_s" if angular else "m_s": rule.max_value}
            if rule != max_joint_speed(joint, **params):
                raise invalid
            return _joint_reader(model, joint, angular)
        case ["position", joint, low, high]:
            angular = rule.unit == "rad"
            bounds = (low, high)
            ranges = {"radians" if angular else "meters": bounds}
            if rule != joint_position_limit(joint, **ranges):
                raise invalid
            return _joint_reader(model, joint, angular, bounds)
        case _:
            raise invalid
