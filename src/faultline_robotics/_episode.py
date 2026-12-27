"""Shared capture and episode boundaries for single-environment MuJoCo adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .integration import MujocoRecorder, SimulationInputs
from .scoring import Report
from .trace import EpisodeEnd, Reading, Scenario, Task

if TYPE_CHECKING:
    import mujoco as mj


def flag(value: object, name: str) -> bool:
    if not isinstance(value, bool | np.bool_):
        raise RuntimeError(f"Expected one boolean {name} flag per transition")
    return bool(value)


def _terminal_success(value: object) -> bool | None:
    """Accept Meta-World's exact floating success bit only in the configured info field."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, float | np.floating) and value in (0.0, 1.0):
        return bool(value)
    return None


class PhysicsEpisode:
    """Observe integrations on a scratch state without changing live observables."""

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        scenario: Task | Scenario,
        *,
        completed: Callable[[mj.MjData], bool | np.bool_ | None] | None,
        readings: Mapping[str, Callable[[mj.MjData], Reading]] | None,
        released: Callable[[mj.MjData], bool | None] | None,
        policy_id: str,
        seed: int,
        settled: bool,
        inputs: SimulationInputs | None = None,
        checkpoint_revision: str | None = None,
    ) -> None:
        import mujoco as mj

        from .sim import STATE, _valid

        if isinstance(scenario, Task) and scenario.stop_on_success:
            raise ValueError(
                "Use stop_on_success in a caller-owned live loop. For a terminating environment use early_success_key."
            )
        self._interval = scenario.control_interval
        self._horizon = scenario.steps - 1
        if self._horizon % self._interval:
            raise ValueError("Set steps to 1 + number of actions * control_interval")
        if type(settled) is not bool:
            raise ValueError("Specify whether the start settled")
        self._model = model
        self._data = data
        self._shadow = mj.MjData(model)
        self._state = np.empty(mj.mj_stateSize(model, STATE))
        self._snapshot()
        self._recorder = MujocoRecorder(
            model,
            self._shadow,
            scenario,
            completed=completed,
            readings=readings,
            released=released,
            policy_id=policy_id,
            seed=seed,
            settled=settled and _valid(data),
            inputs=inputs,
            checkpoint_revision=checkpoint_revision,
        )
        self._step = 0
        self._ended = False
        self._failed = False
        self._success_key = scenario.early_success_key if isinstance(scenario, Task) else None
        self._end: EpisodeEnd | None = None
        if self._recorder.settled and not self._recorder.capture(0):
            raise ValueError("Invalid MuJoCo baseline. Reset and settle the environment.")

    def _snapshot(self) -> None:
        import mujoco as mj

        from .sim import STATE

        mj.mj_getState(self._model, self._data, self._state, STATE)
        mj.mj_setState(self._model, self._shadow, self._state, STATE)

    def _attached(self) -> bool:
        raise NotImplementedError

    def _check_episode(self) -> None:
        from .sim import _valid

        if self._failed:
            raise RuntimeError("Recording interrupted. Reset and create a new recorder.")
        if (
            not self._attached()
            or self._data.time != self._shadow.time
            or (
                self._recorder.settled
                and (
                    not np.array_equal(self._data.qpos, self._shadow.qpos)
                    or not np.array_equal(self._data.qvel, self._shadow.qvel)
                )
            )
        ):
            self._failed = True
            raise RuntimeError(
                "Environment reset or stepped outside the recorder. Record again."
            )
        if self._recorder.settled and not _valid(self._data):
            self._failed = True
            raise RuntimeError("Simulator warning or invalid state. Record again.")

    def _begin_action(self) -> int:
        self._check_episode()
        if self._ended or self._step >= self._horizon:
            raise RuntimeError("Episode ended. Save before resetting the environment.")
        # Even a failure after the final integration must block a saved pass.
        self._failed = True
        return self._step + self._interval

    def _integrated(self) -> None:
        from .sim import _valid

        self._step += 1
        self._snapshot()
        if self._recorder.settled and (
            not _valid(self._data) or not self._recorder.capture(self._step)
        ):
            raise RuntimeError(
                "Simulator warning, invalid state or skipped physics step. "
                "Capture every integration."
            )

    def _finish_action(self, terminated: bool, truncated: bool, info: object) -> None:
        if not isinstance(info, Mapping):
            raise RuntimeError("Expected a single environment info mapping")
        if flag(info.get("TimeLimit.truncated", False), "TimeLimit.truncated"):
            truncated = True
        if "final_observation" in info or "final_obs" in info:
            raise RuntimeError("Automatic resets are unsupported. Save before resetting.")
        self._ended = terminated or truncated
        if self._ended and self._success_key and self._recorder.settled:
            success = _terminal_success(info.get(self._success_key))
            self._end = EpisodeEnd(self._step, terminated, truncated, success)
        self._failed = False
        self._check_episode()

    def save(self, output: str | Path) -> Report:
        """Save the original budget, all observed samples and any terminal evidence."""
        self._check_episode()
        return self._recorder.save(output, end=self._end)
