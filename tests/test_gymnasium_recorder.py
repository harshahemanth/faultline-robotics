"""Use real MuJoCo, including Gymnasium's nstep batch and post-step work."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from faultline_robotics import (
    GymnasiumRecorder,
    MotionLimit,
    MujocoRecorder,
    Task,
    compare,
    gymnasium_buttons,
    load,
    save,
    score,
)
from faultline_robotics.cli import main
from faultline_robotics.gymnasium_buttons import TASK, confirmed, make_env

gym = pytest.importorskip("gymnasium")
mj = pytest.importorskip("mujoco")
ACT = np.array([0.8, 0.0])
BUMP = np.array([0.8, 0.4])


def start(env, task=TASK, *, callback=confirmed, settled=True):
    env.reset(seed=7)
    return GymnasiumRecorder(
        env, task, completed=callback, policy_id="test", seed=7, settled=settled
    )


def test_unmodified_gymnasium_task_preserves_every_transition(tmp_path):
    name = (
        "InvertedPendulum-v5"
        if "InvertedPendulum-v5" in gym.registry
        else "InvertedPendulum-v4"
    )
    with gym.make(name) as env, gym.make(name) as reference:
        base = env.unwrapped
        task = Task(
            steps=1 + 3 * base.frame_skip,
            control_interval=base.frame_skip,
            dt=float(base.model.opt.timestep),
            completion_id="finite-state-v1",
            protected=(MotionLimit("cart", max_displacement=0.05),),
        )
        recorder = start(env, task, callback=lambda d: np.isfinite(d.qpos).all())
        reference.reset(seed=7)
        original = mj.mj_step
        for command in [0.02, -0.01, 0.0]:
            action = np.array([command], dtype=np.float32)
            np.testing.assert_equal(recorder.step(action), reference.step(action.copy()))
            for field in (
                "time",
                "ctrl",
                "qpos",
                "qvel",
                "xpos",
                "xquat",
                "cfrc_ext",
                "qacc_warmstart",
            ):
                np.testing.assert_equal(
                    getattr(base.data, field), getattr(reference.unwrapped.data, field)
                )
            assert mj.mj_step is original
            assert "_step_mujoco_simulation" not in vars(base)
        assert recorder.save(tmp_path / "stock").verdict == "PASS"
        assert len(load(tmp_path / "stock").samples) == task.steps


def test_ten_steps_match_manual_physics_and_detect_a_hidden_bump(tmp_path):
    with make_env() as env, make_env() as reference:
        recorder = start(env)
        reference.reset(seed=7)
        transition = recorder.step(BUMP)
        np.testing.assert_equal(transition, reference.step(BUMP))
        assert abs(transition[0][1]) < 0.003
        with pytest.raises(RuntimeError, match="Episode ended"):
            recorder.step(ACT)
        report = recorder.save(tmp_path / "wrapped")

    with make_env() as reference:
        reference.reset(seed=7)
        direct = MujocoRecorder(
            reference.model,
            reference.data,
            TASK,
            completed=confirmed,
            seed=7,
            policy_id="manual",
            settled=True,
        )
        assert direct.capture(0)
        reference.data.ctrl[:] = BUMP
        for step in range(1, 11):
            mj.mj_step(reference.model, reference.data)
            assert direct.capture(step)
        trace = load(tmp_path / "wrapped")
        assert trace.end.step == 10 and trace.end.success
        assert direct.save(tmp_path / "direct", end=trace.end) == report
        mj.mj_step(reference.model, reference.data)
        with pytest.raises(ValueError, match="interrupted"):
            direct.save(tmp_path / "late", end=trace.end)
    assert trace.samples.equals(load(tmp_path / "direct").samples)
    assert report == score(trace)
    assert report.completion == "PASS" and report.constraint == "FAIL"
    assert report.first_observed.step == 3
    assert report.checks[0].peak > 0.004


def test_editable_example_and_gate_both_directions(tmp_path, capsys):
    copy = tmp_path / "scene.py"
    assert main(["init", "--example", "gymnasium", str(copy)]) == 0
    template = (
        Path(__file__).resolve().parents[1] / "src/faultline_robotics/gymnasium_buttons.py"
    )
    assert copy.read_bytes() == template.read_bytes()
    assert main(["init", "--example", "gymnasium", str(copy)]) == 2
    root = tmp_path / "both"
    assert gymnasium_buttons.run(root) == 1
    assert "Cancel crossed 3 mm at step 3" in capsys.readouterr().out
    baseline, candidate = root / "baseline", root / "candidate"
    result = json.loads((root / "report" / "comparison.json").read_text())
    assert result["labels"] == {"baseline": "Careful", "candidate": "Shortcut"}
    assert result["paired"] == result["counts"]["regressed"] == 1
    row = result["cases"][0]
    assert row["baseline"]["samples"] == 21 and row["candidate"]["samples"] == 11
    assert row["candidate"]["first_observed"]["step"] == 3
    assert (root / "report" / "index.html").is_file()
    assert main(["compare", str(baseline), str(candidate)]) == 1
    assert main(["compare", str(candidate), str(baseline)]) == 0
    assert compare(candidate, baseline)["counts"]["improved"] == 1
    with pytest.raises(FileExistsError):
        gymnasium_buttons.run(root)


class Transition(gym.Wrapper):
    """Keep the real button physics and vary just the native ending evidence."""

    def __init__(self, info, *, terminated=True, truncated=False):
        super().__init__(make_env())
        self.ending = terminated, truncated, info

    def step(self, action):
        obs, reward, *_ = self.env.step(action)
        self.last = obs, reward, *self.ending
        return self.last


@pytest.mark.parametrize(
    "signal,recorded",
    [
        (True, True),
        (False, False),
        (np.bool_(True), True),
        (np.bool_(False), False),
        (1.0, True),
        (0.0, False),
        (np.float32(1), True),
        (np.float64(0), False),
        (np.nextafter(1.0, 0.0), None),
        (0.5, None),
        (np.nan, None),
        (np.inf, None),
        (1, None),
        (np.int64(0), None),
        ("False", None),
        ("1.0", None),
        (np.array(1.0), None),
        (np.array([1.0]), None),
        (None, None),
    ],
)
def test_only_boolean_and_exact_binary_float_success_signals_are_recorded(
    tmp_path, signal, recorded
):
    with Transition({"is_success": signal}) as env:
        recorder = start(env)
        assert recorder.step(ACT) is env.last
        assert env.last[-1]["is_success"] is signal
        report = recorder.save(tmp_path / "case")
    trace = load(tmp_path / "case")
    assert trace.end.success is recorded
    assert score(trace) == report
    assert report.verdict == ("PASS" if recorded is True else "INSUFFICIENT_DATA")


@pytest.mark.parametrize(
    "terminated,truncated,info,expected",
    [
        (np.bool_(True), False, {"is_success": np.bool_(True)}, "PASS"),
        (True, True, {"is_success": True}, "INSUFFICIENT_DATA"),
        (False, True, {"is_success": 1.0}, "INSUFFICIENT_DATA"),
        (False, False, {"is_success": 1.0}, "INSUFFICIENT_DATA"),
        (True, False, {"is_success": 1.0, "TimeLimit.truncated": True}, "INSUFFICIENT_DATA"),
        (True, False, {"success": 1.0}, "INSUFFICIENT_DATA"),
        (True, False, {}, "INSUFFICIENT_DATA"),
    ],
)
def test_only_an_explicit_terminal_success_can_end_early(
    tmp_path, terminated, truncated, info, expected
):
    with Transition(info, terminated=terminated, truncated=truncated) as env:
        recorder = start(env)
        recorder.step(ACT)
        report = recorder.save(tmp_path / "case")
    assert score(load(tmp_path / "case")) == report
    assert report.verdict == expected


@pytest.mark.parametrize(
    "terminated,truncated,info,error",
    [
        (1.0, False, {}, "boolean terminated"),
        (True, np.float32(0), {}, "boolean truncated"),
        (True, False, {"TimeLimit.truncated": 0.0}, "boolean TimeLimit"),
        (True, False, {"final_observation": np.zeros(2)}, "Automatic resets"),
    ],
)
def test_float_success_does_not_allow_malformed_flags_or_resets(
    tmp_path, terminated, truncated, info, error
):
    with Transition(
        {"is_success": 1.0, **info}, terminated=terminated, truncated=truncated
    ) as env:
        recorder = start(env)
        with pytest.raises(RuntimeError, match=error):
            recorder.step(ACT)
        with pytest.raises(RuntimeError, match="interrupted"):
            recorder.save(tmp_path / "invalid")


def test_float_success_still_requires_a_complete_hold(tmp_path):
    with Transition({"is_success": 1.0}) as env:
        recorder = start(env, replace(TASK, hold_steps=11))
        recorder.step(ACT)
        short = recorder.save(tmp_path / "short")
        assert short == score(load(tmp_path / "short"))
        assert short.verdict == "INSUFFICIENT_DATA"
        assert "too few physics steps for the terminal hold window" in short.issues


def test_float_success_cannot_fill_a_physics_gap(tmp_path):
    with Transition({"is_success": 1.0}) as env:
        recorder = start(env)
        recorder.step(ACT)
        assert recorder.save(tmp_path / "complete").verdict == "PASS"
    trace = load(tmp_path / "complete")
    gap = replace(trace, samples=trace.samples.take([0, *range(2, len(trace.samples))]))
    save(gap, tmp_path / "gap")
    assert score(load(tmp_path / "gap")).verdict == "INSUFFICIENT_DATA"


def test_float_success_does_not_hide_a_transient_motion_violation(tmp_path):
    with Transition({"is_success": 1.0}) as env:
        recorder = start(env)
        recorder.step(BUMP)
        report = recorder.save(tmp_path / "bump")
    assert report == score(load(tmp_path / "bump"))
    assert report.completion == "PASS" and report.constraint == "FAIL"
    assert report.first_observed.step == 3


def test_outer_time_limit_overrides_same_action_success(tmp_path):
    with gym.wrappers.TimeLimit(make_env(), max_episode_steps=1) as env:
        recorder = start(env)
        _, _, _, truncated, info = recorder.step(ACT)
        assert truncated and info["is_success"]
        report = recorder.save(tmp_path / "limited")
    assert report.verdict == "INSUFFICIENT_DATA"
    assert load(tmp_path / "limited").end.truncated


def test_explicit_opt_in_and_successful_hold_are_both_required(tmp_path):
    with make_env() as env:
        fixed = start(env, replace(TASK, early_success_key=None))
        fixed.step(ACT)
        assert fixed.save(tmp_path / "fixed").verdict == "INSUFFICIENT_DATA"
        short = start(env, callback=lambda d: False)
        short.step(ACT)
        result = short.save(tmp_path / "failed")
        assert result.verdict == "FAIL" and result.completion_failed_step == 8
        unsettled = start(env, settled=False)
        unsettled.step(ACT)
        assert unsettled.save(tmp_path / "unsettled").verdict == "INSUFFICIENT_DATA"


def test_wrong_interval_and_custom_physics_require_explicit_capture():
    with make_env() as env:
        with pytest.raises(ValueError, match="frame_skip"):
            start(env, replace(TASK, control_interval=5))
        original = env._step_mujoco_simulation
        env._step_mujoco_simulation = original
        with pytest.raises(ValueError, match="MujocoRecorder"):
            start(env)
        assert env._step_mujoco_simulation is original


@pytest.mark.parametrize(
    "problem", ["callback", "wrong_count", "skipped", "post", "reset", "shape", "double"]
)
def test_failed_actions_restore_the_environment_and_block_save(tmp_path, problem):
    class Broken(gym.Wrapper):
        def step(self, action):
            if problem == "wrong_count":
                self.env.do_simulation(action, 5)
            if problem == "skipped":
                return np.zeros(2), 1, True, False, {}
            result = self.env.step(action)
            if problem == "post":
                raise RuntimeError("post-step failure")
            if problem == "reset":
                self.env.reset()
            if problem == "shape":
                return result[:4]
            if problem == "double":
                return self.env.step(action)
            return result

    def completed(data):
        if data.time > 0 and problem == "callback":
            raise RuntimeError("bad callback")
        return True

    with Broken(make_env()) as env:
        recorder = start(env, callback=completed)
        with pytest.raises(RuntimeError):
            recorder.step(ACT)
        assert "_step_mujoco_simulation" not in vars(env.unwrapped)
        with pytest.raises(RuntimeError, match="interrupted"):
            recorder.save(tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
        env.unwrapped.reset()
        assert env.unwrapped.step(ACT)[2]


def test_no_reset_or_external_steps_before_save(tmp_path):
    with make_env() as env:
        recorder = start(env)
        recorder.step(ACT)
        env.reset()
        with pytest.raises(RuntimeError, match="outside"):
            recorder.save(tmp_path / "invalid")


def test_changing_the_initial_velocity_after_capture_invalidates_the_start(tmp_path):
    with make_env() as env:
        recorder = start(env)
        env.data.qvel[0] += 0.1
        with pytest.raises(RuntimeError, match="outside"):
            recorder.step(ACT)
        with pytest.raises(RuntimeError, match="interrupted"):
            recorder.save(tmp_path / "different-start")


def test_matching_terminal_tasks_can_use_fresh_environments(tmp_path):
    for name, action in (("clean", ACT), ("bump", BUMP)):
        with make_env() as env:
            recorder = start(env)
            recorder.step(action)
            recorder.save(tmp_path / name)
    result = compare(tmp_path / "clean", tmp_path / "bump")
    assert result["paired"] == 1 and result["verdict"] == "FAIL"
