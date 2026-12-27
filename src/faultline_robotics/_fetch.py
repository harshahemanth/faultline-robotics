"""Gymnasium Robotics FetchPush. Keep the environment's own post-step work intact."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np

from .integration import Context


class FetchPushBatch:
    """Split only the stock FetchPush-v4 batch. No global MuJoCo hooks."""

    def __init__(self, base: Any, interval: int) -> None:
        import mujoco as mj

        push = import_module("gymnasium_robotics.envs.fetch.push").MujocoFetchPushEnv
        robot = import_module("gymnasium_robotics.envs.robot_env")
        fetch = import_module("gymnasium_robotics.envs.fetch.fetch_env").MujocoFetchEnv
        self._base = base
        self._mj = mj
        self._methods = {
            "step": robot.BaseRobotEnv.step,
            "_mujoco_step": robot.MujocoRobotEnv._mujoco_step,
            "_step_callback": fetch._step_callback,
        }
        if (
            type(base) is not push
            or getattr(base.spec, "id", None) != "FetchPush-v4"
            or not self._stock()
        ):
            raise ValueError(
                "Use the standard FetchPush-v4 loop or call MujocoRecorder.capture "
                "after each mj_step in your own loop."
            )
        if base.n_substeps != 20 or interval != base.n_substeps:
            raise ValueError(
                "Set control_interval to env.unwrapped.n_substeps (20 for FetchPush-v4)"
            )
        self._goal = np.asarray(base.goal, dtype=np.float64).copy()
        if self._goal.shape != (3,) or not np.isfinite(self._goal).all():
            raise ValueError("Reset FetchPush-v4 and obtain a finite goal before recording")
        self._threshold = float(base.distance_threshold)
        if not np.isfinite(self._threshold) or self._threshold <= 0:
            raise ValueError("FetchPush-v4 needs a finite, positive distance threshold")
        self._fingers = [
            int(base.model.joint(f"robot0:{side}_gripper_finger_joint").qposadr[0])
            for side in ("l", "r")
        ]
        self._qpos = base.data.qpos.copy()
        self._qvel = base.data.qvel.copy()

    def _stock(self) -> bool:
        base = self._base
        return bool(
            base._mujoco is self._mj
            and base.block_gripper
            and all(
                name not in vars(base)
                and getattr(getattr(base, name), "__func__", None) is method
                for name, method in self._methods.items()
            )
        )

    def context(self, ctx: Context) -> Context:
        # Fetch samples the goal outside MjData. A seed alone cannot prove it matched.
        extra = np.asarray([*self._goal, self._threshold], dtype="<f8").tobytes()

        def with_goal(digest: str) -> str:
            return hashlib.sha256(b"FetchPush-v4\0" + digest.encode() + extra).hexdigest()

        inputs = ctx.inputs
        if inputs is not None:
            inputs = replace(inputs, start_sha256=with_goal(inputs.start_sha256))
        return replace(ctx, start=with_goal(ctx.start), inputs=inputs)

    def attached(self) -> bool:
        base = self._base
        return bool(
            self._stock()
            and base.n_substeps == 20
            and base.distance_threshold == self._threshold
            and np.array_equal(base.goal, self._goal)
        )

    def matches_pose(self) -> bool:
        data = self._base.data
        return bool(
            np.array_equal(data.qpos, self._qpos) and np.array_equal(data.qvel, self._qvel)
        )

    def step(self, env: Any, action: Any, capture: Callable[[], None]) -> Any:
        base = self._base
        model, data = base.model, base.data
        ran = False

        def batch(action: Any) -> None:
            nonlocal ran
            if ran or base.data is not data or base.model is not model or base.n_substeps != 20:
                raise RuntimeError("Expected one unmodified FetchPush batch per action")
            ran = True
            # Fetch already applied the action. The stock method only calls
            # mj_step(nstep=20). Observe every integration, including the last.
            for _ in range(20):
                self._mj.mj_step(model, data)
                capture()
            # The native callback will zero the two finger positions before
            # producing the observation. Predict that edit without applying it.
            self._qpos[:] = data.qpos
            self._qpos[self._fingers] = 0.0
            self._qvel[:] = data.qvel

        base._mujoco_step = batch
        try:
            return env.step(action)
        finally:
            del base._mujoco_step
