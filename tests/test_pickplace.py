"""Exercise the editable PickPlace example, including its pre-recording pose window."""

import json
import runpy
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from faultline_robotics import Context, TaskRecorder, load, score
from faultline_robotics import robosuite_pickplace as pickplace
from faultline_robotics.cli import main


def panda_robot():
    return SimpleNamespace(gripper=SimpleNamespace(joints=("left_finger", "right_finger")))


def test_pickplace_template_is_editable_without_a_simulator(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for package in ("robosuite", "mujoco"):
        monkeypatch.setitem(sys.modules, package, None)
    command = ["init", "--example", "pickplace"]
    assert main(command) == 0
    script = tmp_path / "robosuite_pickplace.py"
    assert "python robosuite_pickplace.py runs/pickplace" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as help_exit:
        runpy.run_path(str(script), run_name="__main__")
    assert help_exit.value.code == 0
    assert "PickPlace" in capsys.readouterr().out
    script.write_text("# my controller")
    assert main(command) == 2
    assert script.read_text() == "# my controller"


def test_pickplace_missing_simulator_leaves_no_partial_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "robosuite", None)
    script = tmp_path / "my scene.py"
    assert main(["init", "--example", "pickplace", str(script)]) == 0
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [str(script), str(output)])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script), run_name="__main__")
    assert error.value.code == 2
    assert "robosuite" in capsys.readouterr().err.lower()
    assert not output.exists()


def test_pickplace_preserves_existing_results(tmp_path):
    report = tmp_path / "index.html"
    report.write_text("previous results")
    with pytest.raises(FileExistsError):
        pickplace.run(tmp_path)
    assert report.read_text() == "previous results"


def test_approach_height_is_measured_from_the_grasp():
    can = np.array([0.01, -0.05, 0.84])
    for height in pickplace.HEIGHTS.values():
        approach, grasp, *_ = pickplace.waypoints(can, height)
        np.testing.assert_allclose(grasp[1] - can, [0, 0, 0.021])
        np.testing.assert_allclose(approach[1] - grasp[1], [0, 0, 0.214])


@pytest.fixture
def window():
    # Seven readings at 20 Hz span 300 ms. The first pose is the reference.
    return [
        (tick * 0.05, np.tile([0.0, 0, 0, 1, 0, 0, 0], (4, 1)), np.zeros(9))
        for tick in range(7)
    ]


def test_settling_ignores_quaternion_sign_and_small_contact_jitter(window):
    poses = window[3][1]
    poses[0, 0] = 0.0002
    poses[1, 3:] *= -1
    assert pickplace.still_enough(window)


def test_settling_rejects_an_incomplete_window(window):
    assert not pickplace.still_enough(window[1:])


@pytest.mark.parametrize("objects, joints", [(3, 9), (4, 8)], ids=["object", "finger"])
def test_settling_needs_every_object_and_robot_joint(window, objects, joints):
    partial = [(time, poses[:objects], robot[:joints]) for time, poses, robot in window]
    assert not pickplace.still_enough(partial)


@pytest.mark.parametrize("time", [0.10, 0.17, np.nan])
def test_settling_checks_each_timestamp_even_when_endpoints_match(window, time):
    window[3] = (time, *window[3][1:])
    assert not pickplace.still_enough(window)


@pytest.mark.parametrize("value", [0.0005, 0.0006, np.nan])
def test_settling_rejects_transient_or_unknown_translation(window, value):
    window[3][1][2, 1] = value
    assert not pickplace.still_enough(window)


@pytest.mark.parametrize(
    "quat", [[0, 0, 0, 0], [2, 0, 0, 0], [np.cos(0.006), 0, 0, np.sin(0.006)]]
)
def test_settling_rejects_invalid_or_rotated_objects(window, quat):
    window[3][1][3, 3:] = quat
    assert not pickplace.still_enough(window)


@pytest.mark.parametrize("joint", [0, 8], ids=["arm", "finger"])
def test_settling_checks_robot_joints(window, joint):
    window[3][2][joint] = 0.0011
    assert not pickplace.still_enough(window)


@pytest.mark.parametrize("moving_tick, expected", [(17, True), (18, False), (21, False)])
def test_only_the_last_seven_hold_actions_count(moving_tick, expected):
    # Reuse live joint arrays like MuJoCo so any accidental aliasing hides the motion.
    pose = np.array([0.0, 0, 0, 1, 0, 0, 0])
    data = SimpleNamespace(time=0.0, warning=SimpleNamespace(number=np.zeros(1)))
    data.joint = lambda name: SimpleNamespace(
        qpos=pose if name.endswith("_joint0") else np.zeros(1)
    )

    def step(action):
        data.time += 0.05
        tick = round(data.time / 0.05)
        pose[0] = 0.002 if tick == moving_tick else 0.0
        return tick, 0.0, False, {}

    env = SimpleNamespace(
        sim=SimpleNamespace(data=SimpleNamespace(_data=data)), step=step, robots=[panda_robot()]
    )
    observation, settled = pickplace.settle_pickplace(env)
    assert observation == 24
    assert settled is expected


@pytest.mark.parametrize("done", [True, False], ids=["early end", "simulator warning"])
def test_interrupted_reset_stops_immediately(done):
    data = SimpleNamespace(warning=SimpleNamespace(number=np.array([int(not done)])))
    env = SimpleNamespace(
        sim=SimpleNamespace(data=SimpleNamespace(_data=data)),
        robots=[panda_robot()],
        step=lambda action: ("last", 0.0, done, {}),
    )
    assert pickplace.settle_pickplace(env) == ("last", False)


@pytest.mark.parametrize(
    "shortcut_mm, adjusted_mm, expected_exit",
    [
        pytest.param(None, 0, 2, id="missing shortcut sample"),
        pytest.param(12, None, 2, id="missing fix sample"),
        pytest.param(0, 0, 1, id="no regression"),
        pytest.param(12, 12, 1, id="failed fix"),
        pytest.param(12, 0, 0, id="reproduced and fixed"),
    ],
)
def test_pickplace_exit_code_depends_on_both_comparisons(
    tmp_path, monkeypatch, shortcut_mm, adjusted_mm, expected_exit
):
    # Feed short traces into the regular scorer and report writer.
    task = replace(pickplace.TASK, steps=3, hold_steps=1)
    still = ((0, 0, 0), (1, 0, 0, 0))
    motion = {"baseline": 0, "shortcut": shortcut_mm, "adjusted": adjusted_mm}

    def record(env, route, output):
        recorder = TaskRecorder(task, settled=True, source="fixture")
        for step in range(3):
            poses = {limit.body: still for limit in task.protected}
            if step == 1:
                mm = motion[route]
                poses["Milk_main"] = None if mm is None else ((mm / 1000, 0, 0), still[1])
            recorder.capture(step, completed=step == 2, poses=poses)
        trace = recorder.finish()
        Context("fixture", "1", "cpu", "scene", "start", 7, route).save(trace, output)
        return score(trace)

    monkeypatch.setattr(pickplace, "make_env", lambda: Mock(seed=7))
    monkeypatch.setattr(pickplace, "record", record)
    output = tmp_path / "results"
    assert pickplace.run(output) == expected_exit
    assert (output / "index.html").is_file()


def test_native_pickplace_blocks_the_shortcut_and_accepts_a_fresh_fix(tmp_path):
    suite = pytest.importorskip("robosuite")
    mj = pytest.importorskip("mujoco")
    if suite.__version__ not in {"1.4.0", "1.5.2"} or mj.__version__ != "3.3.7":
        pytest.skip("PickPlace requires robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7")
    root = tmp_path / "results"
    assert pickplace.run(root) == 0
    page = (root / "index.html").read_text()
    assert "connect-src 'none'" in page
    payload = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
    blocked = json.loads((root / "regression/comparison.json").read_text())
    fixed = json.loads((root / "report/comparison.json").read_text())
    assert payload["report"] == blocked
    assert payload["example"]["alternative"] == fixed
    assert (blocked["verdict"], fixed["verdict"]) == ("FAIL", "PASS")
    assert blocked["counts"]["regressed"] == fixed["counts"]["improved"] == 1
    seed = 7 if suite.__version__ == "1.4.0" else 720
    assert payload["example"]["mode"].endswith(f"Seed {seed}")
    for route in ("baseline", "shortcut", "adjusted"):
        assert json.loads((root / route / "context.json").read_text())["seed"] == seed
        samples = load(root / route).samples
        np.testing.assert_array_equal(samples["step"].to_numpy(), np.arange(6626))
        assert samples["completed"][-50:].to_pylist() == [True] * 50
    shortcut = load(root / "shortcut").samples
    xyz = np.column_stack([shortcut[f"Milk_main.{axis}"].to_numpy() for axis in "xyz"])
    first = np.flatnonzero(np.linalg.norm(xyz - xyz[0], axis=1) > 0.010)[0]
    event = blocked["cases"][0]["first_new_motion"]
    assert (event["body"], event["rule"], event["step"]) == (
        "Milk_main",
        "displacement_m",
        first,
    )
