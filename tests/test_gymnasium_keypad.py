"""Check the optional Gymnasium example against the raw MuJoCo loop."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import MujocoRecorder, compare, load

gym = pytest.importorskip("gymnasium")
mj = pytest.importorskip("mujoco")
example = Path(__file__).resolve().parents[1] / "examples" / "gymnasium_keypad.py"
keypad = SimpleNamespace(**runpy.run_path(str(example)))


def test_keypad_satisfies_gymnasium_env_api():
    from gymnasium.utils.env_checker import check_env

    with keypad.Keypad() as env:
        check_env(env, skip_render_check=True)


def test_between_observations_matches_direct_mujoco(tmp_path):
    with keypad.Keypad() as env:
        wrapped, observed = keypad.record(env, tmp_path / "gym", bump=True)

    model = mj.MjModel.from_xml_string(keypad.SCENE)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    direct = MujocoRecorder(
        model,
        data,
        keypad.TASK,
        completed=keypad.confirmed,
        policy_id="direct",
        seed=7,
        settled=True,
    )
    assert direct.capture(0)
    depths = [0.0]
    for step in range(1, keypad.TASK.steps):
        data.qfrc_applied[:] = (0.8 if step > 50 else 0, 0.4 if 50 < step <= 100 else 0)
        mj.mj_step(model, data)
        depths.append(abs(data.joint("cancel").qpos[0]))
        assert direct.capture(step)
    reference = direct.save(tmp_path / "direct")
    assert load(tmp_path / "gym").samples.equals(load(tmp_path / "direct").samples)
    assert wrapped == reference
    assert wrapped.completion == "PASS" and wrapped.constraint == "FAIL"
    limit = keypad.TASK.protected[0].max_displacement
    assert max(depths[::50]) == observed < limit < max(depths)
    assert (
        wrapped.first_observed.step == next(i for i, x in enumerate(depths) if x > limit) == 65
    )


def test_missing_capture_cannot_turn_a_clean_run_into_a_pass(tmp_path, monkeypatch):
    capture = MujocoRecorder.capture

    def drop_one(self, step):
        return True if step == 65 else capture(self, step)

    with keypad.Keypad() as env:
        keypad.record(env, tmp_path / "before", bump=True)
        monkeypatch.setattr(MujocoRecorder, "capture", drop_one)
        report, _ = keypad.record(env, tmp_path / "gap", bump=False)
    steps = load(tmp_path / "gap").samples["step"].to_pylist()
    assert steps[64:66] == [64, 66] and steps[-1] == 150
    assert report.verdict == "INSUFFICIENT_DATA"
    assert "missing physics steps" in report.issues
    result = compare(tmp_path / "before", tmp_path / "gap")
    assert result["verdict"] == "INSUFFICIENT_DATA" and result["counts"]["improved"] == 0


def test_time_limit_stops_capture_without_shortening_the_task(tmp_path):
    with gym.wrappers.TimeLimit(keypad.Keypad(), max_episode_steps=2) as env:
        result, _ = keypad.record(env, tmp_path / "short", bump=False)
        assert env.unwrapped.after_physics is None
    trace = load(tmp_path / "short")
    assert len(trace.samples) == 101 and trace.scenario.steps == 151
    assert result.verdict == "INSUFFICIENT_DATA"


def test_observation_only_capture_misses_transient_but_never_passes(tmp_path):
    with keypad.Keypad() as env:
        env.reset(seed=7)
        recorder = MujocoRecorder(
            env.model,
            env.data,
            keypad.TASK,
            completed=keypad.confirmed,
            policy_id="observation-only",
            seed=7,
            settled=True,
        )
        assert recorder.capture(0)
        for action in [(0.0, 0.0), (0.8, 0.4), (0.8, 0.0)]:
            env.step(np.array(action))
            assert recorder.capture(env.physics_step)
        report = recorder.save(tmp_path / "sparse")
    assert load(tmp_path / "sparse").samples["step"].to_pylist() == [0, 50, 100, 150]
    assert report.first_observed is None
    assert report.verdict == "INSUFFICIENT_DATA"


def test_recording_does_not_change_gym_transitions(tmp_path):
    class Transitions(gym.Wrapper):
        def step(self, action):
            observation, reward, terminated, truncated, info = super().step(action)
            transitions.append((observation.tolist(), reward, terminated, truncated, info))
            return observation, reward, terminated, truncated, info

    transitions = []
    with Transitions(keypad.Keypad()) as env:
        keypad.record(env, tmp_path / "recorded", bump=True)
        assert env.unwrapped.after_physics is None
        recorded = transitions.copy()
        transitions.clear()
        env.reset(seed=7)
        for action in [(0.0, 0.0), (0.8, 0.4), (0.8, 0.0)]:
            observation, reward, terminated, truncated, _ = env.step(np.array(action))
            assert env.observation_space.contains(observation)
        assert reward == 1.0 and terminated and not truncated
        assert transitions == recorded


def test_demo_writes_a_matched_improvement_once(tmp_path):
    output = tmp_path / "keypad"
    assert keypad.run(output) == 0
    result = json.loads((output / "report/comparison.json").read_text())
    assert result["counts"]["improved"] == 1
    assert result["cases"][0]["baseline"]["first_observed"]["control"] == 1
    assert (output / "report/index.html").is_file()
    with pytest.raises(FileExistsError):
        keypad.run(output)
