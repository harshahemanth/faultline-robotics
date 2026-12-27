"""Record a single native robosuite episode without changing its physics loop."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ._episode import PhysicsEpisode, flag
from .integration import SimulationInputs
from .trace import Reading, Scenario, Task

if TYPE_CHECKING:
    import mujoco as mj

_SPLIT_HINT = (
    "Recording split physics requires sim.step1 and a writable sim.step2. "
    "Recreate the environment with lite_physics=False to use sim.step."
)
_STEP_HINT = (
    "Use a native robosuite environment with sim.step "
    "or call MujocoRecorder.capture after each mj_step."
)


class RobosuiteRecorder(PhysicsEpisode):
    """Create after reset and settling. Use step in place of env.step, then save.

    Observe each integration after sim.step in the standard loop or after
    sim.step2 in lite mode. Completion and release callbacks receive a scratch
    MjData with current integration state and body poses. Use one recorder
    per episode and one caller per environment.
    """

    def __init__(
        self,
        env: Any,
        scenario: Task | Scenario,
        *,
        completed: Callable[[mj.MjData], bool | np.bool_ | None] | None = None,
        readings: Mapping[str, Callable[[mj.MjData], Reading]] | None = None,
        released: Callable[[mj.MjData], bool | None] | None = None,
        policy_id: str,
        seed: int,
        settled: bool | np.bool_,
        inputs: SimulationInputs | None = None,
        checkpoint_revision: str | None = None,
    ) -> None:
        import mujoco as mj

        self._env = env
        try:
            self._lite_physics = bool(getattr(env, "lite_physics", False))
            self._sim = env.sim
            self._model = self._sim.model._model
            self._data = self._sim.data._data
            dt = float(env.model_timestep)
            control_dt = float(env.control_timestep)
            if not (
                isinstance(self._model, mj.MjModel)
                and isinstance(self._data, mj.MjData)
                and getattr(self._data, "model", self._model) is self._model
                and callable(env.step)
            ):
                raise TypeError
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(_STEP_HINT) from exc
        methods = ("step1", "step2") if self._lite_physics else ("step",)
        if not hasattr(self._sim, "__dict__") or not all(
            callable(getattr(self._sim, name, None)) for name in methods
        ):
            raise ValueError(_SPLIT_HINT if self._lite_physics else _STEP_HINT)
        if not math.isclose(dt, scenario.dt, abs_tol=1e-12, rel_tol=0) or not math.isclose(
            control_dt, scenario.control_interval * scenario.dt, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError("Match dt and control_interval to the robosuite control rate")
        super().__init__(
            self._model,
            self._data,
            scenario,
            completed=completed,
            readings=readings,
            released=released,
            policy_id=policy_id,
            seed=seed,
            settled=settled,
            inputs=inputs,
            checkpoint_revision=checkpoint_revision,
        )

    def _attached(self) -> bool:
        return bool(
            self._env.sim is self._sim
            and self._sim.model._model is self._model
            and self._sim.data._data is self._data
            and bool(getattr(self._env, "lite_physics", False)) == self._lite_physics
        )

    def step(self, action: Any) -> Any:
        """Run one unchanged control action and return robosuite's original transition."""
        stop = self._begin_action()
        start = self._step
        sim = self._sim
        # robosuite 1.5 exposes both paths. Only step2 advances split physics.
        method = "step2" if self._lite_physics else "step"
        original = getattr(sim, method)
        instance_method = method in vars(sim)

        def capture_step(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            self._integrated()
            return result

        try:
            setattr(sim, method, capture_step)
        except (AttributeError, TypeError) as exc:
            raise RuntimeError(_SPLIT_HINT if self._lite_physics else _STEP_HINT) from exc
        try:
            transition = self._env.step(action)
        finally:
            if instance_method:
                setattr(sim, method, original)
            else:
                delattr(sim, method)
        if self._step != stop:
            observed = self._step - start
            hint = "Check control_interval or use MujocoRecorder after each mj_step."
            if self._lite_physics and observed == 0 and self._data.time != self._shadow.time:
                hint = _SPLIT_HINT
            raise RuntimeError(
                f"Expected {self._interval} sim.{method} calls per action, "
                f"observed {observed}. {hint}"
            )
        if not isinstance(transition, tuple) or len(transition) != 4:
            raise RuntimeError(
                "Use the native robosuite step returning obs, reward, done, info."
            )
        _, _, done, info = transition
        self._finish_action(flag(done, "done"), False, info)
        return transition
