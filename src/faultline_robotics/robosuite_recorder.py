"""Record a single native robosuite episode without changing its physics loop."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .integration import MujocoRecorder
from .scoring import Report
from .trace import Scenario, Task

if TYPE_CHECKING:
    import mujoco as mj


class RobosuiteRecorder:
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

        from .sim import STATE, _valid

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
        self._interval = scenario.control_interval
        self._horizon = scenario.steps - 1
        if not math.isclose(dt, scenario.dt, abs_tol=1e-12, rel_tol=0) or not math.isclose(
            control_dt, self._interval * scenario.dt, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError("Match dt and control_interval to the robosuite control rate")
        if self._horizon % self._interval:
            raise ValueError("Set steps to 1 + number of actions * control_interval")
        if type(settled) is not bool:
            raise ValueError("Specify whether the start settled")

        # Refreshing kinematics on live data can change what robosuite's
        # observables read immediately after sim.step. Isolate the refresh.
        self._shadow = mj.MjData(self._model)
        self._state = np.empty(mj.mj_stateSize(self._model, STATE))
        self._snapshot()
        self._recorder = MujocoRecorder(
            self._model,
            self._shadow,
            scenario,
            completed=completed,
            released=released,
            policy_id=policy_id,
            seed=seed,
            settled=settled and _valid(self._data),
        )
        self._step = 0
        self._ended = False
        self._failed = False
        if self._recorder.settled and not self._recorder.capture(0):
            raise ValueError("Invalid MuJoCo baseline. Reset and settle the environment.")

    def _snapshot(self) -> None:
        import mujoco as mj

        from .sim import STATE

        mj.mj_getState(self._model, self._data, self._state, STATE)
        mj.mj_setState(self._model, self._shadow, self._state, STATE)

    def _check_episode(self) -> None:
        from .sim import _valid

        if self._failed:
            raise RuntimeError("Recording interrupted. Reset and create a new recorder.")
        if (
            self._env.sim is not self._sim
            or self._sim.model._model is not self._model
            or self._sim.data._data is not self._data
            or self._data.time != self._shadow.time
            or (
                self._recorder.settled
                and not np.array_equal(self._data.qpos, self._shadow.qpos)
            )
        ):
            self._failed = True
            raise RuntimeError(
                "Environment reset or stepped outside the recorder. Record again."
            )
        if self._recorder.settled and not _valid(self._data):
            self._failed = True
            raise RuntimeError("Simulator warning or invalid state. Record again.")

    def step(self, action: Any) -> Any:
        """Run one unchanged control action and return robosuite's original transition."""
        from .sim import _valid

        self._check_episode()
        if self._ended or self._step >= self._horizon:
            raise RuntimeError("Episode ended. Save before resetting the environment.")
        # Fail closed even if the environment throws after the final integration.
        self._failed = True
        stop = self._step + self._interval
        sim = self._sim
        original = sim.step
        instance_method = "step" in vars(sim)

        def capture_step(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            self._step += 1
            self._snapshot()
            if self._recorder.settled and (
                not _valid(self._data) or not self._recorder.capture(self._step)
            ):
                raise RuntimeError(
                    "Simulator warning, invalid state or skipped physics step. "
                    "Use one mj_step per sim.step."
                )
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
        _, _, done, _ = transition
        self._ended = bool(done)
        self._failed = False
        self._check_episode()
        return transition

    def save(self, output: str | Path) -> Report:
        """Score the episode without shortening its planned horizon on early termination."""
        self._check_episode()
        return self._recorder.save(output)
