"""Small synthetic evidence tests. No model or Linux environment required."""

import json

import numpy as np
import pytest

from faultline_robotics import Outcome, compare
from faultline_robotics.cli import main
from faultline_robotics.libero import BODIES, HORIZON, INTERVAL, rescore, save_episode

PASS = Outcome.PASS
FAIL = Outcome.FAIL
UNKNOWN = Outcome.INSUFFICIENT_DATA


def episode(controls=2, success=True):
    samples = 1 + controls * INTERVAL
    poses = np.zeros((samples, len(BODIES), 7))
    poses[:, :, 3] = 1
    poses[:, 0, 1] = np.linspace(-0.2, 0.2, samples)
    rows = [[k, *values.ravel()] for k, values in enumerate(poses)]
    actions = [[i, success and i == controls - 1, *([0.0] * 7)] for i in range(controls)]
    return {
        "poses": rows,
        "actions": actions,
        "settled": True,
        "error": None,
        "metadata": {"fixture": True},
    }


def test_regressions_gate_blocks_new_object_failure_and_reports_both_changes(tmp_path):
    # A matched one-control fixture isolates the change of affected object.
    baseline, candidate = tmp_path / "before", tmp_path / "after"
    for path, body in ((baseline, "milk_1"), (candidate, "butter_1")):
        run = episode(controls=1)
        run["poses"][6][1 + 7 * BODIES.index(body)] = 0.012
        run["metadata"].update(
            platform="fixture",
            mujoco="fixture",
            robosuite="fixture",
            numpy="fixture",
            torch="fixture",
            python="fixture",
            python_train="fixture",
            action_mode="fixture",
            libero_source="fixture",
            lerobot_source="fixture",
            bddl_sha256="a" * 64,
            starts_sha256="b" * 64,
            initial_state_sha256="c" * 64,
            seed=0,
            reset_index=0,
            quiet_steps=25,
            policy=path.name,
            weights_sha256=("d" if path == baseline else "e") * 64,
        )
        save_episode(path, **run)
    assert compare(baseline, candidate)["verdict"] == "FAIL"
    result = compare(baseline, candidate, gate="regressions")
    row = result["cases"][0]
    assert row["baseline"]["first_observed"]["body"] == "milk_1"
    assert row["candidate"]["first_observed"]["body"] == "butter_1"
    assert row["change"] == "regressed" and row["candidate"]["verdict"] == "FAIL"
    assert row["motion_changes"] == [
        {"body": "butter_1", "rule": "displacement_m", "change": "regressed"},
        {"body": "milk_1", "rule": "displacement_m", "change": "improved"},
    ]
    assert result["verdict"] == "FAIL"


def test_transient_and_native_success(tmp_path, capsys):
    run = episode()
    # A protected item moves at step 6, then returns long before the next action.
    body = "milk_1"
    column = 1 + 7 * BODIES.index(body)
    run["poses"][6][column] = 0.012
    run["poses"][8][8] = 0.04
    save_episode(tmp_path / "test", **run)
    report = rescore(tmp_path / "test")
    assert report.completion == PASS
    assert report.constraint == report.verdict == FAIL
    assert report.first_body == body and report.first_observed.step == 6
    assert report.first_observed.rule == "displacement_m"
    assert main(["inspect", str(tmp_path / "test")]) == 0
    assert "milk_1" in capsys.readouterr().out
    assert main(["rescore", str(tmp_path / "test"), "--json"]) == 1
    evidence = json.loads(capsys.readouterr().out)
    assert evidence["first_observed"]["step"] == 6
    assert evidence["first_body"] == body


@pytest.mark.parametrize(
    "steps,success,expected",
    [(1, True, PASS), (HORIZON, False, FAIL), (1, False, UNKNOWN), (0, False, UNKNOWN)],
)
def test_success_or_full_horizon_required(tmp_path, steps, success, expected):
    save_episode(tmp_path / "test", **episode(steps, success))
    report = rescore(tmp_path / "test")
    assert report.completion == report.verdict == expected
    assert report.constraint == (UNKNOWN if expected == UNKNOWN else PASS)
    if expected == UNKNOWN:
        assert report.task_motion is None
    else:
        assert report.task_motion.peak_rise_m == 0
        assert report.task_motion.close_commands == 0
        assert report.task_motion.first_close_control is None


def test_task_motion_uses_every_integration_and_raw_gripper_sign(tmp_path):
    run = episode(controls=3)
    run["poses"][8][3] = 0.125
    run["actions"][1][-1] = 1.04
    run["actions"][2][-1] = -1.1
    save_episode(tmp_path / "case", **run)
    motion = rescore(tmp_path / "case").task_motion
    assert motion.peak_rise_m == 0.125
    assert motion.close_commands == 1
    assert motion.first_close_control == 1


def test_nonfinite_rise_cannot_pass(tmp_path):
    run = episode()
    run["poses"][0][3] = -1e308
    run["poses"][1][3] = 1e308
    save_episode(tmp_path / "case", **run)
    report = rescore(tmp_path / "case")
    assert report.task_motion is None and report.completion == UNKNOWN
    assert "invalid target rise" in report.issues


@pytest.mark.parametrize(
    "mutation",
    [
        "truncated",
        "missing",
        "duplicate",
        "nonfinite",
        "not settled",
        "sim warning",
        "invalid quaternion",
        "early success",
        "missing control",
        "null action",
        "null success",
        "nan target",
    ],
)
def test_no_false_pass_on_bad_evidence(tmp_path, mutation):
    run = episode()
    rows = run["poses"]
    if mutation == "truncated":
        rows.pop()
    elif mutation == "missing":
        del rows[9]
    elif mutation == "duplicate":
        rows[6][0] = 5
    elif mutation == "nonfinite":
        rows[-1][8] = np.nan
    elif mutation == "not settled":
        run["settled"] = False
    elif mutation == "sim warning":
        run["error"] = "invalid state"
    elif mutation == "invalid quaternion":
        rows[3][11] = 0
    elif mutation == "early success":
        run["actions"][0][1] = True
    elif mutation == "missing control":
        del run["actions"][0]
    elif mutation == "null action":
        run["actions"][0][2] = None
    elif mutation == "null success":
        run["actions"][0][1] = None
    elif mutation == "nan target":
        rows[4][1] = np.nan
    save_episode(tmp_path / "test", **run)
    report = rescore(tmp_path / "test")
    assert report.issues and report.verdict == UNKNOWN


def test_first_rotation_survives_later_interruption(tmp_path):
    run = episode()
    run["poses"][17][11:15] = [np.cos(0.15), 0, 0, np.sin(0.15)]
    del run["poses"][-10:]
    run["error"] = "interruption"
    save_episode(tmp_path / "test", **run)
    report = rescore(tmp_path / "test")
    assert report.first_body == "butter_1"
    assert report.first_observed.rule == "rotation_rad"
    assert report.first_observed.step == 17
    assert report.completion == UNKNOWN and report.verdict == FAIL


def test_wrong_task_cannot_pass(tmp_path, capsys):
    path = tmp_path / "test"
    save_episode(path, **episode())
    manifest = path / "libero.json"
    meta = json.loads(manifest.read_text())
    meta["task_id"] = 1
    manifest.write_text(json.dumps(meta))
    assert main(["rescore", str(path), "--json"]) == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize(("step", "control"), [(1, 0), (25, 0), (26, 1), (50, 1)])
def test_peak_last_sample_and_action_boundary(tmp_path, step, control):
    run = episode(controls=3)
    run["poses"][step][8] = 0.011
    run["poses"][step + 1][8] = 0.014
    run["poses"][-1][8] = 0.003
    save_episode(tmp_path / "case", **run)
    result = rescore(tmp_path / "case")
    assert result.first_control == control and result.first_observed.step == step
    assert result.max_displacement.body == "butter_1"
    assert result.max_displacement.step == step + 1
    assert result.max_displacement.peak_m == pytest.approx(0.014)
    assert result.max_displacement.last_m == pytest.approx(0.003)


def test_invalid_last_reading_does_not_turn_into_zero(tmp_path):
    run = episode()
    run["poses"][10][8] = 0.02
    run["poses"][-1][8] = None
    save_episode(tmp_path / "case", **run)
    result = rescore(tmp_path / "case")
    assert result.constraint == FAIL
    assert result.max_displacement.peak_m == pytest.approx(0.02)
    assert result.max_displacement.last_m is None
