"""Force measurements refer to the recorded configuration, including sample zero."""

from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import (
    GymnasiumRecorder,
    MujocoRecorder,
    Recorder,
    RobosuiteRecorder,
    Rule,
    Scenario,
    Task,
    evaluate_mujoco,
    load,
    max_contact_force,
    score,
)

mj = pytest.importorskip("mujoco")
from faultline_robotics.sim import capture_pose, integration_state  # noqa: E402


def peak_normal(data):
    wrench = np.empty(6)
    largest = 0.0
    for index in range(data.ncon):
        mj.mj_contactForce(data.model, data, index, wrench)
        largest = max(largest, float(wrench[0]))
    return largest


def peak_external(data):
    return np.linalg.norm(data.cfrc_ext[:, 3:], axis=1).max()


def assert_unchanged(recorded, plain):
    # The integration state includes solver warm-start, actuator and applied forces.
    np.testing.assert_array_equal(
        integration_state(recorded.model, recorded), integration_state(plain.model, plain)
    )
    # A forward pass on the live state can change these without advancing time.
    assert recorded.ncon == plain.ncon
    for field in ("xpos", "qacc", "efc_force", "qfrc_constraint", "cfrc_ext", "sensordata"):
        np.testing.assert_array_equal(getattr(recorded, field), getattr(plain, field))


def test_half_cheetah_force_matches_every_post_step_and_preserves_gymnasium(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # Some MuJoCo versions log compiler warnings to CWD.
    gym = pytest.importorskip("gymnasium")
    name = "HalfCheetah-v5" if "HalfCheetah-v5" in gym.registry else "HalfCheetah-v4"
    seed, actions = 7, 20
    rng = np.random.default_rng(seed)
    with gym.make(name) as env, gym.make(name) as control, gym.make(name) as reference:
        for instance in (env, control, reference):
            instance.reset(seed=seed)
        live, plain, physics = (e.unwrapped for e in (env, control, reference))
        task = Task(
            steps=1 + actions * live.frame_skip,
            control_interval=live.frame_skip,
            dt=float(live.model.opt.timestep),
            completion_id="finite",
            rules=(Rule("normal", "1", 5, "N"), Rule("external", "1", 5, "N")),
        )
        recorder = GymnasiumRecorder(
            env,
            task,
            seed=seed,
            policy_id="impact",
            settled=True,
            completed=lambda d: np.isfinite(d.qpos).all(),
            readings={"normal": peak_normal, "external": peak_external},
        )

        def reference_forces():
            # Independent single-step rollout. Refresh a full copy of the native data
            # because mj_step's original force buffers can refer to the prior pose.
            check = copy(physics.data)
            mj.mj_forward(physics.model, check)
            mj.mj_rnePostConstraint(physics.model, check)
            return peak_normal(check), peak_external(check)

        expected = [reference_forces()]
        assert_unchanged(live.data, plain.data)
        for _ in range(actions):
            action = rng.choice([-1.0, 1.0], size=live.action_space.shape).astype(np.float32)
            np.testing.assert_equal(recorder.step(action.copy()), control.step(action.copy()))
            assert_unchanged(live.data, plain.data)
            physics.data.ctrl[:] = action
            for _ in range(live.frame_skip):
                mj.mj_step(physics.model, physics.data)
                expected.append(reference_forces())
        report = recorder.save(tmp_path / "cheetah")
        assert_unchanged(live.data, plain.data)

    trace = load(tmp_path / "cheetah")
    forces = np.asarray(expected)
    assert forces[:, 0].max() > 1000 and forces[:, 1].max() > 1000
    for column, values in zip(("normal", "external"), forces.T, strict=True):
        np.testing.assert_array_equal(trace.samples[column + ".reading"].to_numpy(), values)
    assert report == score(trace)
    assert report.completion == "PASS" and report.constraint == report.verdict == "FAIL"
    assert report.first_observed.step == np.flatnonzero((forces > 5).any(axis=1))[0]


IMPACT = """
<mujoco>
  <option gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <geom type="plane" size="1 1 .01" solref=".005 1"/>
    <body name="weight" pos="0 0 .052">
      <joint type="slide" name="slide" axis="0 0 1"/>
      <geom type="sphere" size=".05" mass="10" solref=".005 1"/>
      <site name="pad" size=".03" pos="0 0 -.05"/>
    </body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
  <sensor>
    <touch name="load" site="pad"/>
    <jointpos name="height" joint="slide"/>
    <jointvel name="speed" joint="slide"/>
  </sensor>
</mujoco>
"""


def impact_data(model):
    data = mj.MjData(model)
    data.ctrl[0] = 4
    data.qfrc_applied[0] = -1
    data.qvel[0] = -2
    return data


def robosuite_loop(model, data, split, interval):
    """Use the native MuJoCo calls behind the two robosuite stepping conventions."""
    sim = SimpleNamespace(
        model=SimpleNamespace(_model=model),
        data=SimpleNamespace(_data=data),
        step=lambda: mj.mj_step(model, data),
        step1=lambda: mj.mj_step1(model, data),
        step2=lambda: mj.mj_step2(model, data),
    )

    def step(action):
        for _ in range(interval):
            if split:
                sim.step1()
                sim.step2()
            else:
                sim.step()
        return data.qpos.copy(), 0.0, False, {}

    return SimpleNamespace(
        sim=sim,
        step=step,
        lite_physics=split,
        model_timestep=model.opt.timestep,
        control_timestep=interval * model.opt.timestep,
    )


@pytest.mark.parametrize("loop", ["direct", "robosuite", "robosuite-split"])
def test_impact_agrees_with_native_touch_sensor_without_stepping_live_data(loop, tmp_path):
    model = mj.MjModel.from_xml_string(IMPACT)
    live, plain = impact_data(model), impact_data(model)
    task = Task(
        steps=11,
        control_interval=5,
        completion_id="finite",
        rules=(
            *(Rule(name, "1", 5, "N") for name in ("normal", "touch", "external")),
            max_contact_force("weight", "world", newtons=5),
            max_contact_force("weight", newtons=5, aggregation="max"),
        ),
    )

    def completed(data):
        assert data is not live
        assert data.sensor("height").data[0] == data.qpos[0]
        assert data.sensor("speed").data[0] == data.qvel[0]
        return True

    options = dict(
        policy_id="impact",
        seed=0,
        settled=True,
        completed=completed,
        readings={
            "normal": peak_normal,
            "touch": lambda d: d.sensor("load").data[0],
            "external": peak_external,
        },
    )
    # Euler evaluates the native touch sensor at the start of each step. The
    # controls are constant, so sample i equals the sensor from native step i+1.
    expected = []
    if loop == "direct":
        recorder = MujocoRecorder(model, live, task, **options)
        assert recorder.capture(0)
    else:
        env = robosuite_loop(model, live, loop == "robosuite-split", task.control_interval)
        recorder = RobosuiteRecorder(env, task, **options)
    assert_unchanged(live, plain)
    for step in range(1, task.steps):
        mj.mj_step(model, plain)
        expected.append(float(plain.sensor("load").data[0]))
        if loop == "direct":
            mj.mj_step(model, live)
            assert recorder.capture(step)
        elif step % task.control_interval == 0:
            recorder.step(None)
        else:
            continue
        assert_unchanged(live, plain)
    result = recorder.save(tmp_path / loop)
    assert_unchanged(live, plain)
    mj.mj_step(model, plain)
    expected.append(float(plain.sensor("load").data[0]))
    assert expected[0] == expected[5] == expected[10] == 0 and expected[1] > 5000
    samples = load(tmp_path / loop).samples
    for rule in task.rules:
        np.testing.assert_allclose(
            samples[rule.column].to_numpy(), expected, rtol=1e-12, atol=1e-10
        )
    assert result.verdict == "FAIL" and result.first_observed.step == 1


def touch_recorder(model, data, read):
    return MujocoRecorder(
        model,
        data,
        Task(
            steps=2,
            control_interval=1,
            completion_id="probe",
            rules=(Rule("load", "1", 5, "N"),),
        ),
        policy_id="touch",
        seed=0,
        settled=True,
        completed=lambda d: True,
        readings={"load": read},
    )


def test_initial_contact_before_first_forward_is_measured_and_clears(tmp_path):
    model = mj.MjModel.from_xml_string(IMPACT)
    data = mj.MjData(model)
    data.qpos[0] = -0.006
    assert data.ncon == 0
    recorder = touch_recorder(model, data, lambda d: d.sensor("load").data[0])
    assert recorder.capture(0)
    assert data.ncon == 0
    check = copy(data)
    mj.mj_step(model, check)
    expected = check.sensor("load").data[0]
    assert expected > 5
    # A new position with no contact must not inherit the first sample's force.
    data.qpos[0] = 0.1
    mj.mj_step(model, data)
    assert recorder.capture(1)
    result = recorder.save(tmp_path / "start")
    assert result.verdict == "FAIL" and result.first_observed.step == 0
    assert load(tmp_path / "start").samples["load.reading"].to_pylist() == [expected, 0.0]


def test_disabled_sensors_stop_capture_before_the_rule_can_reuse_a_value(tmp_path):
    model = mj.MjModel.from_xml_string(IMPACT)
    data = impact_data(model)
    seen = []

    def read(d):
        seen.append(d.sensor("load").data[0])
        return seen[-1]

    recorder = touch_recorder(model, data, read)
    assert recorder.capture(0)
    mj.mj_step(model, data)
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_SENSOR
    with pytest.raises(RuntimeError, match="did not refresh every sensor"):
        recorder.capture(1)
    assert seen == [0]
    assert not recorder.capture(1)
    assert recorder.save(tmp_path / "partial").verdict == "INSUFFICIENT_DATA"


def test_stateful_control_is_never_called_twice_or_uninstalled():
    model = mj.MjModel.from_xml_string(IMPACT)
    data = impact_data(model)
    recorder = touch_recorder(model, data, peak_normal)
    assert recorder.capture(0)
    calls = []
    previous = mj.get_mjcb_control()

    def control(model, data):
        calls.append(data.time)

    try:
        mj.set_mjcb_control(control)
        mj.mj_step(model, data)
        with pytest.raises(RuntimeError, match="mjcb_control"):
            recorder.capture(1)
        assert calls == [0.0] and mj.get_mjcb_control() is control
    finally:
        mj.set_mjcb_control(previous)


@pytest.mark.skipif(
    not hasattr(mj.mjtEnableBit, "mjENBL_SLEEP"), reason="No sleep mode in this MuJoCo"
)
def test_sleeping_uses_separate_contact_bookkeeping():
    model = mj.MjModel.from_xml_string(IMPACT)
    model.opt.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
    recorder = touch_recorder(model, impact_data(model), peak_normal)
    with pytest.raises(RuntimeError, match="sleeping enabled"):
        recorder.capture(0)


def test_evaluate_observes_same_instant_as_reading_without_mutating_live_data(tmp_path):
    model = mj.MjModel.from_xml_string(IMPACT)
    data, plain = impact_data(model), impact_data(model)
    observed = []

    def observe(sample):
        observed.append(sample.sensor("load").data[0])
        return sample.ctrl.copy()

    def apply(live, command):
        assert live is data
        live.ctrl[:] = command

    task = Task(
        steps=3, control_interval=1, completion_id="probe", rules=(Rule("normal", "1", 5, "N"),)
    )
    result = evaluate_mujoco(
        model,
        data,
        task,
        lambda action: action,
        observe=observe,
        apply_action=apply,
        completed=lambda d: True,
        readings={"normal": peak_normal},
        output=tmp_path / "run",
        policy_id="hold",
        seed=0,
        settled=True,
    )
    mj.mj_step(model, plain, nstep=2)
    assert_unchanged(data, plain)
    assert result.verdict == "FAIL" and observed[1] > 5000
    assert observed == load(tmp_path / "run").samples["normal.reading"].to_pylist()[:2]


def test_release_callback_sees_the_current_touch_sensor():
    model = mj.MjModel.from_xml_string(IMPACT)
    data = impact_data(model)
    scenario = Scenario(
        steps=2, hold_steps=1, goal=(0, 0, 0.05), target="weight", neighbor="world"
    )
    recorder = Recorder(scenario, settled=True, source="test")
    for step in range(2):
        if step:
            mj.mj_step(model, data)
        capture_pose(
            model, data, recorder, step, released=lambda d: bool(d.sensor("load").data[0] < 5)
        )
    assert recorder.finish().samples["released"].to_pylist() == [True, False]
    assert data.sensor("load").data[0] == 0
