"""Record a single native robosuite episode without changing its physics loop."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ._episode import PhysicsEpisode, flag
from .trace import Scenario, Task

if TYPE_CHECKING:
    import mujoco as mj


class RobosuiteRecorder(PhysicsEpisode):
    """Create after reset and settling. Use step in place of env.step, then save.

    Tested with the native robosuite 1.4.0 loop. Each sim.step must advance
    one integration. Completion and release callbacks receive a scratch
    MjData with current integration state and body poses. Use one recorder
    per episode and one caller per environment.
    """

    def __init__(
        self,
        env: Any,
        scenario: Task | Scenario,
        *,
        completed: Callable[[mj.MjData], bool | np.bool_ | None] | None = None,
        released: Callable[[mj.MjData], bool | None] | None = None,
        policy_id: str,
        seed: int,
        settled: bool,
    ) -> None:
        import mujoco as mj

        self._env = env
        try:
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
                and callable(self._sim.step)
                and hasattr(self._sim, "__dict__")
            ):
                raise TypeError
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Use a native robosuite 1.4.0 environment with sim.step, "
                "or call MujocoRecorder.capture after each mj_step"
            ) from exc
        if not math.isclose(dt, scenario.dt, abs_tol=1e-12, rel_tol=0) or not math.isclose(
            control_dt, scenario.control_interval * scenario.dt, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError("Match dt and control_interval to the robosuite control rate")
        super().__init__(
            self._model,
            self._data,
            scenario,
            completed=completed,
            released=released,
            policy_id=policy_id,
            seed=seed,
            settled=settled,
        )

    def _attached(self) -> bool:
        return bool(
            self._env.sim is self._sim
            and self._sim.model._model is self._model
            and self._sim.data._data is self._data
        )

    def step(self, action: Any) -> Any:
        """Run one unchanged control action and return robosuite's original transition."""
        stop = self._begin_action()
        sim = self._sim
        original = sim.step
        instance_method = "step" in vars(sim)

        def capture_step(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            self._integrated()
            return result

        sim.step = capture_step
        try:
            transition = self._env.step(action)
        finally:
            if instance_method:
                sim.step = original
            else:
                del sim.step
        if self._step != stop:
            raise RuntimeError(
                f"Expected {self._interval} sim.step calls per action. "
                "Check control_interval or use MujocoRecorder after each mj_step."
            )
        if not isinstance(transition, tuple) or len(transition) != 4:
            raise RuntimeError(
                "Use the native robosuite step returning obs, reward, done, info."
            )
        _, _, done, info = transition
        self._finish_action(flag(done, "done"), False, info)
        return transition
