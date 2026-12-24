"""Opt-in orientation checks for existing Task recordings, in radians."""

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .trace import _name

Axis = tuple[float, float, float]


@dataclass(frozen=True)
class Upright:
    """Replace one body's full rotation check with an absolute tilt check."""

    body: str
    max_tilt: float
    local_up: Axis = (0.0, 0.0, 1.0)

    def __post_init__(self) -> None:
        _name(self.body)
        if (
            not isinstance(self.max_tilt, Real)
            or isinstance(self.max_tilt, bool)
            or not 0 < self.max_tilt <= math.pi
        ):
            raise ValueError("max_tilt must be positive and at most pi radians")
        axis = self.local_up
        if (
            not isinstance(axis, tuple | list)
            or len(axis) != 3
            or not all(isinstance(x, Real) and not isinstance(x, bool) for x in axis)
        ):
            raise ValueError("local_up must contain three real numbers")
        length = math.hypot(*axis)
        if not math.isfinite(length) or length == 0:
            raise ValueError("local_up must be finite and nonzero")
        object.__setattr__(self, "max_tilt", float(self.max_tilt))
        object.__setattr__(
            self, "local_up", tuple(float(x) / length if x else 0.0 for x in axis)
        )


def stays_upright(body: str, *, max_tilt: float, local_up: Axis = (0, 0, 1)) -> Upright:
    """Measure the angle between a signed local axis and world +Z, including step zero.

    Pass this rule to score or compare as upright=. The body's original
    displacement limit still applies. Twisting about its up axis is allowed.
    """
    return Upright(body, max_tilt, local_up)


UprightRules = Upright | list[Upright] | tuple[Upright, ...]


def upright_rules(rules: UprightRules) -> tuple[Upright, ...]:
    """One canonical, immutable rule set for both sides and every case."""
    if isinstance(rules, Upright):
        return (rules,)
    if not isinstance(rules, list | tuple) or not all(isinstance(r, Upright) for r in rules):
        raise ValueError("Use stays_upright rules or a list of them")
    if len({rule.body for rule in rules}) != len(rules):
        raise ValueError("Only one upright rule per protected body is allowed")
    return tuple(sorted(rules, key=lambda rule: rule.body))


def tilt_series(normalized: np.ndarray, local_up: Axis) -> np.ndarray:
    """Rotate local_up into the world using unit body-to-world wxyz quaternions."""
    axis = np.asarray(local_up)
    xyz = normalized[:, 1:]
    twice_cross = 2 * np.cross(xyz, axis)
    up = axis + normalized[:, :1] * twice_cross + np.cross(xyz, twice_cross)
    # Keep the sign of z. An upside-down object has tilt pi, not zero.
    return np.arctan2(np.hypot(up[:, 0], up[:, 1]), up[:, 2])
