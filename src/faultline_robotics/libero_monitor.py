"""Observe robosuite 1.4.0's inner physics loop without changing its kinematics."""

from contextlib import contextmanager

import mujoco as mj
import numpy as np

from faultline_robotics.libero import BODIES, DT, INTERVAL


class Monitor:
    def __init__(self, domain):
        self.sim = domain.sim
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        if not np.isclose(self.model.opt.timestep, DT, rtol=0, atol=1e-12):
            raise ValueError("Expected a 2 ms MuJoCo timestep")
        ids = [domain.obj_body_id[name] for name in BODIES]
        if len(set(ids)) != len(BODIES) or any(i <= 0 or i >= self.model.nbody for i in ids):
            raise ValueError("Expected six distinct non-world bodies")
        joints = self.model.body_jntadr[ids]
        if not (
            np.all(self.model.body_parentid[ids] == 0)
            and np.all(self.model.body_jntnum[ids] == 1)
            and np.all(self.model.jnt_type[joints] == mj.mjtJoint.mjJNT_FREE)
        ):
            raise ValueError("Each tracked object must have a world-frame free joint")
        # For world-parented free bodies the seven qpos entries are the current
        # world position and scalar-first orientation. Reading them avoids both
        # stale xpos and refreshing the live simulator before its sensors run.
        self.qidx = self.model.jnt_qposadr[joints, None] + np.arange(7)
        self.vidx = self.model.jnt_dofadr[joints, None] + np.arange(6)
        self.ids = ids
        self.poses = []
        self.quiet = 0
        self.integrations = 0
        self.recording = False

    def _sample(self):
        self.poses.append((len(self.poses), *self.data.qpos[self.qidx].ravel()))

    def baseline(self):
        if self.recording or self.integrations != 10 * INTERVAL:
            raise ValueError("Expected ten settling actions before recording")
        shadow = mj.MjData(self.model)
        shadow.qpos[:] = self.data.qpos
        mj.mj_kinematics(self.model, shadow)
        derived = np.column_stack((shadow.xpos[self.ids], shadow.xquat[self.ids]))
        if not np.allclose(self.data.qpos[self.qidx], derived, atol=1e-9, rtol=0):
            raise ValueError("Integrated object coordinates disagree with world poses")
        self.recording = True
        self._sample()
        return self.quiet >= 25

    @contextmanager
    def attached(self):
        original = self.sim.step
        instance_step = "step" in vars(self.sim)

        def step(*args, **kwargs):
            previous = self.data.time
            result = original(*args, **kwargs)
            if (
                self.data.warning.number.any()
                or not np.isfinite(self.data.qpos).all()
                or not np.isfinite(self.data.qvel).all()
                or abs((self.data.time - previous) - DT) > 1e-10
            ):
                raise ValueError("Simulator warning, invalid state or skipped physics step")
            self.integrations += 1
            if self.recording:
                self._sample()
            else:
                speeds = np.linalg.norm(self.data.qvel[self.vidx].reshape(-1, 2, 3), axis=2)
                quiet = (speeds[:, 0] < 0.001).all() and (speeds[:, 1] < 0.01).all()
                self.quiet = self.quiet + 1 if quiet else 0
            return result

        self.sim.step = step
        try:
            yield self
        finally:
            if instance_step:
                self.sim.step = original
            else:
                del self.sim.step

    def advance(self, env, action):
        before = self.integrations
        observation, _, terminated, truncated, info = env.step(action)
        if self.integrations - before != INTERVAL:
            raise ValueError("Expected exactly 25 physics steps per control action")
        success = info["is_success"]
        if not isinstance(success, bool | np.bool_):
            raise ValueError("Expected a boolean native success signal")
        return observation, bool(success), terminated or truncated
