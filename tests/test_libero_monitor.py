"""Exercise the adapter on real free bodies with the robosuite 1.4.0 calling convention."""

from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import Outcome
from faultline_robotics.libero import BODIES, INTERVAL, rescore, save_episode

mj = pytest.importorskip("mujoco")
from faultline_robotics.libero_monitor import Monitor  # noqa: E402


class Physics:
    def __init__(self):
        # Deliberately differ from the recorder's body order.
        boxes = "".join(
            f'<body name="{name}" pos="{i} 0 0"><freejoint/><geom type="box" size=".03 .03 .03"/></body>'
            for i, name in enumerate(reversed(BODIES))
        )
        model = mj.MjModel.from_xml_string(
            f'<mujoco><option gravity="0 0 0" timestep=".002"/><worldbody>{boxes}</worldbody></mujoco>'
        )
        self.model = SimpleNamespace(_model=model)
        self.data = SimpleNamespace(_data=mj.MjData(model))

    def step(self):
        mj.mj_step(self.model._model, self.data._data)


class Control:
    def __init__(self):
        self.sim = Physics()
        self.obj_body_id = {name: self.sim.model._model.body(name).id for name in BODIES}
        self.interval = INTERVAL

    def step(self, action):
        for i in range(self.interval):
            if action:
                # Translate and return between control observations.
                self.sim.data._data.qvel[0] = 1 if i < 8 else -1 if i < 16 else 0
            self.sim.step()
        return {}, 0, False, False, {"is_success": False}


def settle(monitor, env):
    for _ in range(10):
        monitor.advance(env, False)
    return monitor.baseline()


def test_substep_hook_observes_excursion_without_changing_state(tmp_path):
    env = Control()
    monitor = Monitor(env)
    with monitor.attached():
        assert settle(monitor, env)
        monitor.advance(env, True)
    assert "step" not in vars(env.sim)
    assert len(monitor.poses) == INTERVAL + 1
    other = Control()
    for _ in range(10):
        other.step(False)
    other.step(True)
    states = []
    for sim in (env.sim, other.sim):
        mask = mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mj.mj_stateSize(sim.model._model, mask))
        mj.mj_getState(sim.model._model, sim.data._data, state, mask)
        states.append(state.tobytes())
    assert states[0] == states[1]
    assert np.allclose(monitor.poses[0][1:], monitor.poses[-1][1:], atol=1e-12)
    save_episode(
        tmp_path / "episode",
        poses=monitor.poses,
        actions=[(0, False, *([0.0] * 7))],
        settled=True,
        error=None,
        metadata={"fixture": True},
    )
    result = rescore(tmp_path / "episode")
    assert result.first_body == BODIES[-1]
    assert result.first_observed.step == 6
    assert result.first_observed.value == pytest.approx(0.012)
    assert result.verdict == Outcome.FAIL


def test_missing_and_aliased_bodies_rejected():
    env = Control()
    env.obj_body_id[BODIES[0]] = env.obj_body_id[BODIES[1]]
    with pytest.raises(ValueError, match="distinct"):
        Monitor(env)
    del env.obj_body_id[BODIES[0]]
    with pytest.raises(KeyError):
        Monitor(env)


def test_substep_mismatch_detaches_hook():
    env = Control()
    env.interval = INTERVAL - 1
    with pytest.raises(ValueError, match="25 physics"), Monitor(env).attached() as monitor:
        monitor.advance(env, False)
    assert "step" not in vars(env.sim)


def test_simulator_warning_removes_hook():
    env = Control()
    with pytest.raises(ValueError, match="warning"), Monitor(env).attached() as monitor:
        assert settle(monitor, env)
        env.sim.data._data.warning[0].number = 1
        monitor.advance(env, False)
    assert "step" not in vars(env.sim)
    assert len(monitor.poses) == 1


def test_no_settled_baseline_for_moving_body():
    env = Control()
    env.sim.data._data.qvel[0] = 0.1
    with Monitor(env).attached() as monitor:
        assert not settle(monitor, env)


def test_restores_preexisting_instance_hook_after_error():
    env = Control()
    original = env.sim.step
    env.sim.step = original
    with pytest.raises(RuntimeError), Monitor(env).attached():
        raise RuntimeError("stop")
    assert env.sim.step is original


def test_native_success_must_be_boolean():
    env = Control()
    step = env.step

    def malformed(action):
        return *step(action)[:4], {"is_success": "False"}

    env.step = malformed
    with Monitor(env).attached() as monitor, pytest.raises(ValueError, match="boolean"):
        monitor.advance(env, False)
