"""Exercise the robosuite call boundary with real MuJoCo integrations."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    RobosuiteRecorder,
    Scenario,
    Task,
    compare,
    load,
)

mj = pytest.importorskip("mujoco")

SCENE = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="parcel">
      <joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size="0.02" mass="0.1"/>
    </body>
    <body name="marker" mocap="true" pos="0 1 0"/>
  </worldbody>
</mujoco>
"""
TASK = Task(
    steps=51,
    control_interval=25,
    completion_id="marker-at-goal",
    protected=(MotionLimit("parcel"), MotionLimit("marker")),
)


def completed(data):
    return data.body("marker").xpos[1] == 1


class Sim:
    def __init__(self):
        model = mj.MjModel.from_xml_string(SCENE)
        self.model = SimpleNamespace(_model=model)
        self.data = SimpleNamespace(_data=mj.MjData(model))
        mj.mj_forward(model, self.data._data)

    def step(self, *, with_udd=True):
        mj.mj_step(self.model._model, self.data._data)
        return with_udd


class Env:
    """Same inner call order as robosuite. Only the controller is scripted."""

    control_timestep = 0.05
    model_timestep = 0.002

    def __init__(self, *, calls=25, horizon=2):
        self.sim = Sim()
        self.calls, self.horizon = calls, horizon
        self.ticks = 0
        self.observations = []

    def step(self, action):
        self.action = action
        data = self.sim.data._data
        for i in range(self.calls):
            mj.mj_forward(self.sim.model._model, data)
            data.qvel[0] = action[i % 25]
            assert self.sim.step(with_udd=False) is False
            # This is robosuite's observable update point. Refreshing poses
            # on the live data here would move these readings by a step.
            self.observations.append(data.body("parcel").xpos[0])
        self.ticks += 1
        self.transition = (
            data.qpos.copy(),
            0.75,
            self.ticks >= self.horizon,
            {"k": self.ticks},
        )
        return self.transition


def start(env, *, task=TASK, callback=completed, settled=True):
    return RobosuiteRecorder(
        env, task, completed=callback, policy_id="test", seed=3, settled=settled
    )


def direct(actions, output):
    model = mj.MjModel.from_xml_string(SCENE)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    recorder = MujocoRecorder(
        model, data, TASK, completed=completed, policy_id="test", seed=3, settled=True
    )
    assert recorder.capture(0)
    for step, velocity in enumerate(np.concatenate(actions), 1):
        mj.mj_forward(model, data)
        data.qvel[0] = velocity
        mj.mj_step(model, data)
        assert recorder.capture(step)
    return recorder.save(output)


@pytest.mark.parametrize("bump", [False, True])
def test_exact_samples_and_unchanged_native_transition(tmp_path, bump):
    env, control = Env(), Env()
    recorder = start(env)
    actions = [np.zeros(25), np.zeros(25)]
    if bump:
        actions[1][9:12] = [6.0, 0.0, -6.0]
    for action in actions:
        reference = control.step(action)
        result = recorder.step(action)
        assert env.action is action and result is env.transition
        np.testing.assert_array_equal(result[0], reference[0])
        assert result[1:] == reference[1:] and result[0][0] == 0
        assert "step" not in vars(env.sim)
    assert env.observations == control.observations
    report = recorder.save(tmp_path / "recorded")
    assert report == direct(actions, tmp_path / "reference")
    assert load(tmp_path / "recorded").samples.equals(load(tmp_path / "reference").samples)
    for name in ("recorded", "reference"):
        context = json.loads((tmp_path / name / "context.json").read_text())
        assert context["policy"] == "test" and context["seed"] == 3
    assert compare(tmp_path / "reference", tmp_path / "recorded")["paired"] == 1
    assert report.completion == "PASS"
    if bump:
        assert report.verdict == "FAIL" and report.first_body == "parcel"
        assert report.first_observed.step == 35
    else:
        assert report.verdict == "PASS"


def test_early_done_stops_episode_and_retains_expected_length(tmp_path):
    env = Env(horizon=1)
    recorder = start(env)
    assert recorder.step(np.zeros(25))[2] is True
    with pytest.raises(RuntimeError, match="Episode ended"):
        recorder.step(np.zeros(25))
    report = recorder.save(tmp_path / "short")
    trace = load(tmp_path / "short")
    assert report.verdict == "INSUFFICIENT_DATA" and "missing physics steps" in report.issues
    assert trace.scenario == TASK and len(trace.samples) == 26
    assert env.ticks == 1 and "step" not in vars(env.sim)


@pytest.mark.parametrize(
    "info,expected",
    [
        ({"placed": True}, "PASS"),
        ({"placed": np.bool_(True)}, "PASS"),
        ({"placed": False}, "INSUFFICIENT_DATA"),
        ({"placed": True, "TimeLimit.truncated": True}, "INSUFFICIENT_DATA"),
        ({"placed": "true"}, "INSUFFICIENT_DATA"),
        ({}, "INSUFFICIENT_DATA"),
    ],
)
def test_done_can_end_a_task_only_with_the_configured_success_flag(tmp_path, info, expected):
    class Placing(Env):
        def step(self, action):
            obs, reward, done, _ = super().step(action)
            return obs, reward, done, info

    task = replace(TASK, early_success_key="placed", hold_steps=5)
    env = Placing(horizon=1)
    recorder = start(env, task=task)
    assert recorder.step(np.zeros(25))[-1] is info
    assert recorder.save(tmp_path / "short").verdict == expected
    trace = load(tmp_path / "short")
    assert trace.scenario == task and trace.end.step == 25
    assert trace.end.truncated == info.get("TimeLimit.truncated", False)


@pytest.mark.parametrize("calls", [0, 24, 26, 50])
def test_skipped_or_extra_calls_block_saving_even_at_full_length(tmp_path, calls):
    env = Env(calls=calls)
    recorder = start(env)
    with pytest.raises(RuntimeError, match="25 sim.step calls"):
        recorder.step(np.zeros(25))
    assert "step" not in vars(env.sim)
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("problem", ["batched", "warning", "nonfinite", "exception"])
def test_failure_restores_existing_instance_hook_and_blocks_pass(tmp_path, problem):
    env = Env()
    original = env.sim.step

    def previous(**kwargs):
        result = original(**kwargs)
        if problem == "batched":
            original(**kwargs)
        elif problem == "warning":
            env.sim.data._data.warning.number[0] = 1
        elif problem == "nonfinite":
            env.sim.data._data.qvel[0] = np.nan
        else:
            raise RuntimeError("controller error")
        return result

    env.sim.step = previous
    recorder = start(env)
    with pytest.raises(RuntimeError, match="controller error|skipped physics step"):
        recorder.step(np.zeros(25))
    assert env.sim.step is previous
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")


def test_error_after_last_physics_step_prevents_false_pass(tmp_path):
    class BrokenPostAction(Env):
        def step(self, action):
            transition = super().step(action)
            if transition[2]:
                raise LookupError("observation")
            return transition

    env = BrokenPostAction()
    recorder = start(env)
    recorder.step(np.zeros(25))
    with pytest.raises(LookupError, match="observation"):
        recorder.step(np.zeros(25))
    assert "step" not in vars(env.sim)
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")


@pytest.mark.parametrize("change", ["reset", "replace", "outside", "teleport"])
def test_never_mix_episodes(tmp_path, change):
    env = Env()
    recorder = start(env)
    recorder.step(np.zeros(25))
    if change == "reset":
        mj.mj_resetData(env.sim.model._model, env.sim.data._data)
    elif change == "replace":
        env.sim = Sim()
    elif change == "teleport":
        env.sim.data._data.qpos[0] = 0.08
    else:
        env.step(np.zeros(25))
    with pytest.raises(RuntimeError, match="outside"):
        recorder.step(np.zeros(25))
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "mixed")
    assert "step" not in vars(env.sim)


def test_callback_exception_restores_hook_and_allows_a_fresh_episode(tmp_path):
    env = Env()

    def broken(data):
        if data.time > 0:
            raise LookupError("lost task signal")
        return False

    recorder = start(env, callback=broken)
    with pytest.raises(LookupError, match="lost task signal"):
        recorder.step(np.zeros(25))
    assert "step" not in vars(env.sim)
    env.sim = Sim()
    fresh = start(env)
    for _ in range(2):
        fresh.step(np.zeros(25))
    assert fresh.save(tmp_path / "fresh").verdict == "PASS"


def test_late_warning_blocks_even_a_complete_recording(tmp_path):
    env = Env()
    recorder = start(env)
    for _ in range(2):
        recorder.step(np.zeros(25))
    env.sim.data._data.warning.number[0] += 1
    with pytest.raises(RuntimeError, match="Simulator warning"):
        recorder.save(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_unsupported_transition_points_to_native_api(tmp_path):
    class Wrapper(Env):
        def step(self, action):
            obs, reward, done, info = super().step(action)
            return obs, reward, done, False, info

    env = Wrapper()
    recorder = start(env)
    with pytest.raises(RuntimeError, match="native robosuite"):
        recorder.step(np.zeros(25))
    assert "step" not in vars(env.sim)
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")


def test_existing_instance_hook_is_preserved_on_success_and_unsettled_cannot_pass(tmp_path):
    env = Env()
    prior = env.sim.step
    env.sim.step = prior
    recorder = start(env, settled=False)
    for _ in range(2):
        recorder.step(np.zeros(25))
        assert env.sim.step is prior
    assert recorder.save(tmp_path / "unsettled").verdict == "INSUFFICIENT_DATA"


def test_legacy_release_callback_and_mocap_position_use_the_current_snapshot(tmp_path):
    env = Env()
    scenario = Scenario(
        steps=26, control_interval=25, target="marker", goal=(0, 1.1, 0), neighbor="parcel"
    )
    live = env.sim.data._data

    def released(data):
        assert data is not live
        return bool(data.mocap_pos[0, 1] == 1.1)

    recorder = RobosuiteRecorder(
        env, scenario, released=released, policy_id="legacy", seed=0, settled=True
    )
    live.mocap_pos[0, 1] = 1.1
    recorder.step(np.zeros(25))
    assert recorder.save(tmp_path / "legacy").verdict == "PASS"
    with pytest.raises(RuntimeError, match="Episode ended"):
        recorder.step(np.zeros(25))


def test_incompatible_environments_and_timing_fail_before_the_first_action():
    with pytest.raises(ValueError, match="MujocoRecorder"):
        start(object())
    env = Env()
    for spec in (replace(TASK, control_interval=20), replace(TASK, dt=0.001)):
        with pytest.raises(ValueError, match="control rate"):
            start(env, task=spec)
    with pytest.raises(ValueError, match="number of actions"):
        start(env, task=replace(TASK, steps=50))
    with pytest.raises(ValueError, match="settled"):
        start(env, settled=1)
    assert env.ticks == 0 and "step" not in vars(env.sim)
