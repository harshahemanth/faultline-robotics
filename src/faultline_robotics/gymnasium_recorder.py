"""Record single, native Gymnasium MuJoCo environments at physics rate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from ._episode import PhysicsEpisode, flag
from ._fetch import FetchPushBatch
from .integration import SimulationInputs
from .trace import Reading, Scenario, Task

if TYPE_CHECKING:
    import mujoco as mj


class GymnasiumRecorder(PhysicsEpisode):
    """Attach after a settled reset. Replace env.step with recorder.step for one episode.

    Supports a single standard Gymnasium MujocoEnv or native FetchPush-v4.
    Measurement callbacks read a private post-integration state, including
    contacts, forces and sensors, even between two Gymnasium observations.
    Outer wrappers must preserve one action per step and must not auto-reset.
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

        mujoco_env = import_module("gymnasium.envs.mujoco").MujocoEnv
        self._env = env
        self._base: Any = getattr(env, "unwrapped", None)
        self._fetch: FetchPushBatch | None = None
        fetch_push = type(self._base).__module__ == "gymnasium_robotics.envs.fetch.push"
        if (
            self._base is None
            or not (isinstance(self._base, mujoco_env) or fetch_push)
            or not isinstance(self._base.model, mj.MjModel)
            or not isinstance(self._base.data, mj.MjData)
        ):
            raise ValueError(
                "Use a single Gymnasium MujocoEnv with its standard physics loop or FetchPush-v4. "
                "For a custom loop call MujocoRecorder.capture after each mj_step."
            )
        if fetch_push:
            self._fetch = FetchPushBatch(self._base, scenario.control_interval)
        else:
            self._simulate = self._base._step_mujoco_simulation
            if getattr(
                self._simulate, "__func__", None
            ) is not mujoco_env._step_mujoco_simulation or "_step_mujoco_simulation" in vars(
                self._base
            ):
                raise ValueError(
                    "Use a single Gymnasium MujocoEnv with its standard physics loop. "
                    "For a custom loop call MujocoRecorder.capture after each mj_step."
                )
            if self._base.frame_skip != scenario.control_interval:
                raise ValueError("Set control_interval to env.unwrapped.frame_skip")
        super().__init__(
            self._base.model,
            self._base.data,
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
        if self._fetch:
            self._recorder._context = self._fetch.context(self._recorder._context)

    def _attached(self) -> bool:
        if (
            self._env.unwrapped is not self._base
            or self._base.model is not self._model
            or self._base.data is not self._data
        ):
            return False
        if self._fetch:
            return self._fetch.attached()
        return bool(
            self._base.frame_skip == self._interval
            and "_step_mujoco_simulation" not in vars(self._base)
            and self._base._step_mujoco_simulation == self._simulate
        )

    def _matches_pose(self) -> bool:
        if self._fetch:
            return self._fetch.matches_pose()
        return super()._matches_pose()

    def step(self, action: Any) -> Any:
        """Return the original observation, reward, terminated, truncated and info."""
        stop = self._begin_action()
        if self._fetch:
            transition = self._fetch.step(self._env, action, self._integrated)
        else:
            transition = self._standard_step(action, stop)
        if self._step != stop:
            raise RuntimeError(
                "Expected one Gymnasium simulation batch. "
                "For a custom loop use MujocoRecorder after every mj_step."
            )
        if not isinstance(transition, tuple) or len(transition) != 5:
            raise RuntimeError("Expected obs, reward, terminated, truncated, info")
        _, _, terminated, truncated, info = transition
        self._finish_action(flag(terminated, "terminated"), flag(truncated, "truncated"), info)
        return transition

    def _standard_step(self, action: Any, stop: int) -> Any:
        import mujoco as mj

        def simulate(ctrl: Any, n_frames: int) -> None:
            if n_frames != self._interval or self._step + n_frames != stop:
                raise RuntimeError("Expected one frame_skip batch per Gymnasium action")
            if self._base.model is not self._model or self._base.data is not self._data:
                raise RuntimeError("Environment changed during the action")
            # Split only this instance's batch. Leave the last integration and
            # all post-step work (forces, optional kinematics) to Gymnasium.
            if n_frames > 1:
                self._data.ctrl[:] = ctrl
                for _ in range(n_frames - 1):
                    mj.mj_step(self._model, self._data)
                    self._integrated()
                ctrl = self._data.ctrl
            self._simulate(ctrl, 1)
            self._integrated()

        self._base._step_mujoco_simulation = simulate
        try:
            return self._env.step(action)
        finally:
            del self._base._step_mujoco_simulation
