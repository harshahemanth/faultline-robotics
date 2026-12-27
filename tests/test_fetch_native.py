"""Native FetchPush-v4. Test real transitions and independently integrate every step."""

import json
import math
from copy import copy

import numpy as np
import pytest

from faultline_robotics import (
    GymnasiumRecorder,
    Rule,
    SimulationInputs,
    Task,
    compare,
    fetch_push,
    load,
    max_contact_force,
    max_joint_speed,
    score,
)
from faultline_robotics.cli import main

gym = pytest.importorskip("gymnasium")
robotics = pytest.importorskip("gymnasium_robotics")
mj = pytest.importorskip("mujoco")
gym.register_envs(robotics)

FINGER = "robot0:l_gripper_finger_joint"
ELBOW = "robot0:elbow_flex_joint"


def integration_state(base):
    flag = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(base.model, flag))
    mj.mj_getState(base.model, base.data, state, flag)
    return state.tobytes()


def reference_sample(base):
    """Read from a full copy after one native step and before the finger callback."""
    data = copy(base.data)
    mj.mj_forward(base.model, data)
    fingers = {
        "robot0:gripper_link",
        "robot0:l_gripper_finger_link",
        "robot0:r_gripper_finger_link",
    }
    forces = []
    for index in range(data.ncon):
        bodies = {
            base.model.body(int(base.model.geom_bodyid[g])).name
            for g in data.contact[index].geom
        }
        if "object0" in bodies and bodies & fingers:
            wrench = np.zeros(6)
            mj.mj_contactForce(base.model, data, index, wrench)
            forces.append(float(wrench[0]))
    return (
        math.fsum(forces),
        max(forces, default=0.0),
        data.joint(FINGER).qpos[0],
        abs(data.joint(ELBOW).qvel[0]),
    )


def test_fetch_push_matches_every_substep_and_preserves_native_transitions(tmp_path):
    with (
        gym.make("FetchPush-v4") as env,
        gym.make("FetchPush-v4") as plain,
        gym.make("FetchPush-v4") as reference,
    ):
        for instance in (env, plain, reference):
            obs, settled = fetch_push.start(instance)
            assert settled
        live, control, direct = (item.unwrapped for item in (env, plain, reference))
        assert (
            integration_state(live) == integration_state(control) == integration_state(direct)
        )
        goal = live.goal.copy()
        largest = max_contact_force(
            "object0", "robot0:gripper_link", newtons=800, aggregation="max"
        )
        finger = Rule("finger", "1", 1.0, "m")
        speed = max_joint_speed(ELBOW, rad_s=1000)
        columns = (fetch_push.TOTAL_FORCE, largest, finger, speed)
        task = Task(steps=901, control_interval=20, completion_id="goal", rules=columns)
        recorder = GymnasiumRecorder(
            env,
            task,
            policy_id="fast",
            seed=fetch_push.SEED,
            settled=True,
            completed=lambda d: np.linalg.norm(d.site("object0").xpos - goal)
            < live.distance_threshold,
            readings={finger.name: lambda d: d.joint(FINGER).qpos[0]},
        )
        act = fetch_push.actions(obs, 1.0)
        expected = [reference_sample(direct)]
        for step in range(45):
            action = act(step, obs)
            transition = recorder.step(action.copy())
            np.testing.assert_equal(transition, plain.step(action.copy()))
            obs, _, terminated, truncated, info = transition
            assert "_mujoco_step" not in vars(live)
            direct._set_action(action.copy())
            for _ in range(20):
                mj.mj_step(direct.model, direct.data)
                expected.append(reference_sample(direct))
            direct._step_callback()
            assert (
                integration_state(live)
                == integration_state(control)
                == integration_state(direct)
            )
            assert live.data.joint(FINGER).qpos[0] == 0
            for name in ("qacc", "efc_force", "sensordata", "xpos"):
                np.testing.assert_array_equal(
                    getattr(live.data, name), getattr(control.data, name)
                )
        assert not terminated and truncated and info["is_success"] == 1.0
        report = recorder.save(tmp_path / "fast")
        assert integration_state(live) == integration_state(control)

    trace = load(tmp_path / "fast")
    assert report == score(trace) and trace.samples.num_rows == 901
    for rule, series in zip(columns, np.array(expected).T, strict=True):
        np.testing.assert_array_equal(trace.samples[rule.column].to_numpy(), series)
    forces, _, fingers, _ = np.asarray(expected).T
    assert forces.max() > 800 and forces[::20].max() < 800
    assert np.any(fingers[20::20] != 0)  # measured before the native post-step reset
    assert report.completion == "PASS" and report.constraint == "FAIL"
    assert report.first_observed.step == np.flatnonzero(forces > 800)[0]


def test_fetch_example_blocks_the_fast_push_after_both_placements(tmp_path, capsys):
    output = tmp_path / "example"
    assert fetch_push.run(output) == 0
    report = json.loads((output / "report/comparison.json").read_text())
    assert report["verdict"] == "FAIL"
    assert report["cases"][0]["change"] == "regressed"
    for policy, verdict in (("gentle", "PASS"), ("fast", "FAIL")):
        trace = load(output / policy)
        result = score(trace)
        assert trace.samples.num_rows == 901
        assert result.completion == "PASS" and result.constraint == verdict
        checks = {check.name: check for check in result.checks}
        assert checks[fetch_push.TOTAL_FORCE.name].outcome == verdict
        assert checks[fetch_push.SINGLE_CONTACT.name].outcome == "PASS"
    assert "Normal force" in (output / "report/index.html").read_text()
    walkthrough = capsys.readouterr().out
    assert "Sum FAIL" in walkthrough and walkthrough.count("Largest contact PASS") == 2
    # inspect only displays a result. compare is the gate.
    assert main(["inspect", str(output / "fast")]) == 0
    inspected = capsys.readouterr().out
    assert "Normal force (sum)" in inspected and "Normal force (max)" in inspected
    assert inspected.count("Peak ") == 2 and "faultline.mj/1:" not in inspected
    assert main(["compare", str(output / "gentle"), str(output / "fast")]) == 1
    terminal = capsys.readouterr().out
    assert "N > 800 N" in terminal and "faultline.mj/1:" not in terminal
    assert {c["version"] for c in report["cases"][0]["candidate"]["checks"]} == {
        fetch_push.TOTAL_FORCE.version,
        fetch_push.SINGLE_CONTACT.version,
    }


def make_recorder(env, *, steps=21, interval=20, completed=lambda _: True, inputs=None):
    return GymnasiumRecorder(
        env,
        Task(
            steps=steps,
            control_interval=interval,
            completion_id="test",
            rules=(fetch_push.TOTAL_FORCE,),
        ),
        completed=completed,
        policy_id="test",
        seed=4,
        settled=True,
        inputs=inputs,
    )


@pytest.fixture
def fetch():
    with gym.make("FetchPush-v4") as env:
        env.reset(seed=4)
        yield env


def test_fetch_goal_is_part_of_the_inferred_and_assigned_start(tmp_path):
    inputs = SimulationInputs.from_bytes(
        scene=b"scene", start=b"start", configuration=b"config"
    )
    for i in range(2):
        with gym.make("FetchPush-v4") as env:
            env.reset(seed=4)
            env.unwrapped.goal[0] += i * 0.01
            recorder = make_recorder(env, inputs=inputs)
            recorder.step(np.zeros(4))
            assert recorder.save(tmp_path / str(i)).verdict == "PASS"
    left, right = (
        json.loads((tmp_path / str(i) / "context.json").read_text()) for i in range(2)
    )
    assert left["start"] != right["start"]
    assert left["inputs"]["start_sha256"] != right["inputs"]["start_sha256"]
    assert compare(tmp_path / "0", tmp_path / "1")["verdict"] == "INSUFFICIENT_DATA"


def test_fetch_rejects_other_loops_and_wrong_substep_counts(fetch, monkeypatch):
    with pytest.raises(ValueError, match="n_substeps"):
        make_recorder(fetch, interval=10)
    monkeypatch.setattr(fetch.unwrapped, "_mujoco_step", lambda _: None)
    with pytest.raises(ValueError, match="standard FetchPush"):
        make_recorder(fetch)
    with gym.make("FetchReach-v4") as reach:
        reach.reset(seed=4)
        with pytest.raises(ValueError, match="FetchPush-v4"):
            make_recorder(reach)


@pytest.mark.parametrize("count", [0, 2])
def test_fetch_refuses_skipped_or_repeated_actions(fetch, count, tmp_path):
    class Repeater(gym.Wrapper):
        def step(self, action):
            transition = None
            for _ in range(count):
                transition = self.env.step(action)
            return transition

    recorder = make_recorder(Repeater(fetch))
    with pytest.raises(RuntimeError, match="batch"):
        recorder.step(np.zeros(4))
    assert "_mujoco_step" not in vars(fetch.unwrapped)
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")


def test_fetch_requires_a_finite_goal_and_threshold(fetch):
    base = fetch.unwrapped
    base.distance_threshold = np.nan
    with pytest.raises(ValueError, match="distance threshold"):
        make_recorder(fetch)
    base.goal[0] = np.inf
    with pytest.raises(ValueError, match="finite goal"):
        make_recorder(fetch)


@pytest.mark.parametrize(
    "change", ["goal", "threshold", "qpos", "qvel", "step", "substeps", "reset"]
)
def test_fetch_rejects_edits_between_actions(fetch, tmp_path, change):
    base = fetch.unwrapped
    recorder = make_recorder(fetch)
    recorder.step(np.zeros(4))
    if change == "goal":
        base.goal[0] += 0.01
    elif change == "threshold":
        base.distance_threshold *= 2
    elif change == "qpos":
        base.data.joint(FINGER).qpos[0] = 0.01
    elif change == "qvel":
        base.data.qvel[0] += 0.1
    elif change == "step":
        fetch.step(np.zeros(4))
    elif change == "substeps":
        base.n_substeps -= 1
    else:
        fetch.reset(seed=4)
    with pytest.raises(RuntimeError, match="outside"):
        recorder.save(tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_fetch_restores_the_original_batch_after_a_measurement_error(fetch, tmp_path):
    current = fetch.unwrapped.data.time

    def broken(data):
        if data.time > current:
            raise RuntimeError("measurement failed")
        return True

    recorder = make_recorder(fetch, completed=broken)
    with pytest.raises(RuntimeError, match="measurement failed"):
        recorder.step(np.zeros(4))
    assert "_mujoco_step" not in vars(fetch.unwrapped)
    with pytest.raises(RuntimeError, match="interrupted"):
        recorder.save(tmp_path / "invalid")
    fetch.reset(seed=4)
    fetch.step(np.zeros(4))


def test_fetch_timeout_does_not_pad_missing_physics_steps(tmp_path):
    with gym.make("FetchPush-v4", max_episode_steps=1) as env:
        env.reset(seed=4)
        recorder = make_recorder(env, steps=41)
        assert recorder.step(np.zeros(4))[3]
        result = recorder.save(tmp_path / "short")
    assert result.verdict == "INSUFFICIENT_DATA"
    assert load(tmp_path / "short").samples.num_rows == 21


def test_fetch_unsettled_start_has_no_invented_peak_or_pass(tmp_path, monkeypatch, capsys):
    start = fetch_push.start
    monkeypatch.setattr(fetch_push, "start", lambda env: (start(env)[0], False))
    assert fetch_push.run(tmp_path / "unsettled") == 2
    assert "Peak unknown" in capsys.readouterr().out
