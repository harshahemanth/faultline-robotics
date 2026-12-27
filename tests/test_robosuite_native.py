"""Compare native Panda recordings with independent post-integration captures."""

from copy import copy, deepcopy

import numpy as np
import pytest

from faultline_robotics import (
    MujocoRecorder,
    RobosuiteRecorder,
    Rule,
    Task,
    compare,
    load,
    score,
)
from faultline_robotics import robosuite_reach as reach

suite = pytest.importorskip("robosuite")
if suite.__version__ not in {"1.4.0", "1.5.2"}:
    pytest.skip("Reference scenes target robosuite 1.4.0 and 1.5.2", allow_module_level=True)

MODES = (
    [(None, "")] if suite.__version__ == "1.4.0" else [(None, "default-"), (False, "classic-")]
)


def reference_episode(env, transitions, output):
    """Sample at the native sensor update using a separate copy of the integrated poses."""
    observation, settled = reach.prepare(env)
    goal = observation["cube_pos"] + [0, 0, 0.13]
    eef = "gripper0_eef" if suite.__version__ == "1.4.0" else "gripper0_right_eef"
    live = env.sim.data._data
    shadow = copy(live)
    direct = MujocoRecorder(
        env.sim.model._model,
        shadow,
        reach.TASK,
        policy_id="direct",
        seed=reach.SEED,
        settled=settled,
        completed=lambda data: np.linalg.norm(data.body(eef).xpos - goal) <= 0.010,
    )
    assert direct.capture(0)
    update = env._update_observables
    samples = 0

    def observe(*args, **kwargs):
        nonlocal samples
        shadow.qpos[:] = live.qpos
        shadow.qvel[:] = live.qvel
        shadow.time = live.time
        samples += 1
        assert direct.capture(samples)
        return update(*args, **kwargs)

    env._update_observables = observe
    for action, (expected, reward, done, info), qpos, qvel in transitions:
        actual, value, ended, details = env.step(action)
        assert (value, ended, details) == (reward, done, info)
        np.testing.assert_array_equal(live.qpos, qpos)
        np.testing.assert_array_equal(live.qvel, qvel)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    assert ended and samples == reach.TASK.steps - 1
    return direct.save(output)


@pytest.mark.parametrize(
    "lite, route, verdict",
    [
        pytest.param(lite, route, verdict, id=f"{prefix}{route}-{verdict}")
        for lite, prefix in MODES
        for route, verdict in (("high", "PASS"), ("low", "FAIL"))
    ],
)
def test_native_reach_preserves_observations_and_matches_direct_recording(
    tmp_path, lite, route, verdict
):
    traffic = []
    env = reach.make_env(lite_physics=lite)
    if suite.__version__ == "1.5.2":
        assert env.lite_physics is (lite is None)
    step = env.step

    def collect(action):
        before = action.copy()
        result = step(action)
        data = env.sim.data._data
        traffic.append((before, deepcopy(result), data.qpos.copy(), data.qvel.copy()))
        return result

    env.step = collect
    try:
        report = reach.record(env, route, tmp_path / route)
        assert {"step", "step1", "step2"}.isdisjoint(vars(env.sim))
    finally:
        env.close()
    assert report.completion == "PASS" and report.verdict == verdict
    actions = traffic[reach.SETTLE :]
    assert len(actions) == reach.ACTIONS
    env = reach.make_env(lite_physics=lite)
    try:
        reference = reference_episode(env, actions, tmp_path / "direct")
    finally:
        env.close()
    assert report == reference
    assert load(tmp_path / route).samples.equals(load(tmp_path / "direct").samples)
    assert compare(tmp_path / route, tmp_path / "direct")["paired"] == 1


@pytest.mark.parametrize("lite", [mode for mode, _ in MODES])
def test_panda_force_and_sensor_rules_match_each_native_physics_step(tmp_path, lite):
    import mujoco as mj

    def contact(data):
        wrench = np.empty(6)
        total = 0.0
        for index in range(data.ncon):
            mj.mj_contactForce(data.model, data, index, wrench)
            total += wrench[0]
        return total

    def wrist(data):
        return np.linalg.norm(data.sensordata[wrist_slice])

    env = reach.make_env(lite_physics=lite)
    try:
        _, settled = reach.prepare(env)
        model, live = env.sim.model._model, env.sim.data._data
        index = np.flatnonzero(model.sensor_type == mj.mjtSensor.mjSENS_FORCE)[0]
        start = model.sensor_adr[index]
        wrist_slice = slice(start, start + 3)
        task = Task(
            steps=26,
            control_interval=25,
            completion_id="finite-state-v1",
            rules=(Rule("contact", "1", 0.001, "N"), Rule("wrist", "1", 0.001, "N")),
        )
        expected = []
        update = env._update_observables

        def reference():
            sample = copy(live)
            mj.mj_forward(model, sample)
            expected.append((contact(sample), wrist(sample)))

        def observe(*args, **kwargs):
            reference()
            return update(*args, **kwargs)

        reference()
        env._update_observables = observe
        recorder = RobosuiteRecorder(
            env,
            task,
            completed=lambda d: np.isfinite(d.qpos).all(),
            readings={"contact": contact, "wrist": wrist},
            policy_id="force",
            seed=reach.SEED,
            settled=settled,
        )
        recorder.step(np.array([0.45, 0, 0, 0, 0, 0, 1]))
        report = recorder.save(tmp_path / "panda")
    finally:
        env.close()

    assert len(expected) == task.steps and report.verdict == "FAIL"
    trace = load(tmp_path / "panda")
    for rule, values in zip(task.rules, np.asarray(expected).T, strict=True):
        assert max(values) > 0.001
        np.testing.assert_array_equal(trace.samples[rule.column].to_numpy(), values)


def test_arm_rules_match_native_joint_velocities_between_actions(tmp_path):
    """Compare scratch-state readings with the live Panda at each sensor update."""
    limit = 0.05
    task = Task(
        steps=251,
        control_interval=25,
        completion_id="finite-state-v1",
        rules=(Rule("speed", "1", limit, "rad/s"), Rule("within limit", "1")),
    )

    def speed(data):
        return np.max(np.abs(data.qvel[:7]))

    env = reach.make_env()
    try:
        _, settled = reach.prepare(env)
        live = env.sim.data._data
        reference = [speed(live)]
        update = env._update_observables

        def observe(*args, **kwargs):
            reference.append(speed(live))
            return update(*args, **kwargs)

        env._update_observables = observe
        recorder = RobosuiteRecorder(
            env,
            task,
            completed=lambda data: np.isfinite(data.qpos).all(),
            readings={"speed": speed, "within limit": lambda data: speed(data) <= limit},
            policy_id="probe",
            seed=reach.SEED,
            settled=settled,
        )
        for index in range(10):
            recorder.step(np.array([0.45 if index < 5 else 0, 0, 0, 0, 0, 0, 1]))
        report = recorder.save(tmp_path / "probe")
    finally:
        env.close()

    trace = load(tmp_path / "probe")
    assert len(reference) == task.steps and report == score(trace)
    np.testing.assert_array_equal(trace.samples["speed.reading"].to_numpy(), reference)
    passed = np.asarray(reference) <= limit
    np.testing.assert_array_equal(trace.samples["within limit.reading"].to_numpy(), passed)
    first = np.flatnonzero(~passed)[0]
    assert 0 < first < task.control_interval
    assert all(check.first_observed.step == first for check in report.checks)
