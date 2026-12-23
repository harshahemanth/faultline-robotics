"""Installed entry points and a real CPU physics loop for the drawer example."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    Task,
    compare,
    evaluate_mujoco,
    load,
    score,
)
from faultline_robotics.cli import main


def test_copy_drawer_does_not_need_sim_or_overwrite_edits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("faultline_robotics.cli.find_spec", lambda _: None)
    assert main(["init", "--example", "drawer"]) == 0
    output = capsys.readouterr().out
    assert (
        "faultline-robotics[sim]" in output and "python mujoco_drawer.py runs/drawer" in output
    )
    script = tmp_path / "mujoco_drawer.py"
    assert "completion_id=" in script.read_text()
    script.write_text("# edited")
    assert main(["init", "--example", "drawer"]) == 2
    assert script.read_text() == "# edited"


def test_drawer_demo_without_sim(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mujoco", None)
    monkeypatch.delitem(sys.modules, "faultline_robotics.mujoco_drawer", raising=False)
    monkeypatch.delattr("faultline_robotics.mujoco_drawer", raising=False)
    assert main(["demo", "drawer", str(tmp_path / "out")]) == 2
    assert "faultline-robotics[sim]" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_drawer_real_contact_and_corrected_route(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mujoco")
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "drawer"]) == 0
    assert "left to right  |  FAIL" in capsys.readouterr().out
    root = tmp_path / "faultline-drawer"
    html = (root / "index.html").read_text()
    assert "connect-src 'none'" in html
    data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["report"]["verdict"] == "FAIL"
    assert data["example"]["alternative"]["verdict"] == "PASS"
    assert data["report"]["gate"] == data["example"]["alternative"]["gate"] == "all"
    for route, disturbed in [("left", "milk"), ("right", "glass"), ("center", None)]:
        trace = load(root / route)
        assert len(trace.samples) == 751
        report = score(trace)
        assert report.completion == "PASS" and not report.issues
        assert report.first_body == disturbed
        failed = {c.body for c in report.checks if c.outcome == "FAIL"}
        assert failed == ({disturbed} if disturbed else set())
    for folder, candidate, verdict in [
        ("regression", "right", "FAIL"),
        ("report", "center", "PASS"),
    ]:
        saved = json.loads((root / folder / "comparison.json").read_text())
        assert saved == compare(root / "left", root / candidate)
        assert saved["verdict"] == verdict
    assert compare(root / "left", root / "right", gate="regressions")["verdict"] == "FAIL"
    assert main(["demo", "drawer"]) == 2
    assert "already exists" in capsys.readouterr().err


def test_editable_drawer_runs_standalone(tmp_path):
    pytest.importorskip("mujoco")
    import os

    script = tmp_path / "my scene.py"
    assert main(["init", "--example", "drawer", str(script)]) == 0
    result = subprocess.run(
        [sys.executable, str(script), "output"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "left to center  |  PASS" in result.stdout
    assert (tmp_path / "output/report/index.html").is_file()


@pytest.fixture
def slider():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".002" gravity="0 0 0"/>
      <worldbody>
        <body name="tool"><freejoint/><geom type="sphere" size=".01"/></body>
        <body name="shelf" pos="1 0 0"/>
      </worldbody>
    </mujoco>""")
    task = Task(
        steps=7,
        completion_id="native-v1",
        control_interval=3,
        protected=(MotionLimit("tool", 0.009), MotionLimit("shelf")),
    )
    return model, mj.MjData(model), task


def test_mujoco_records_refreshed_poses_and_native_signal(slider, tmp_path):
    model, data, task = slider
    decision_steps = []

    def apply(state, action):
        decision_steps.append(round(state.time / task.dt))
        state.qvel[0] = action

    result = evaluate_mujoco(
        model,
        data,
        task,
        lambda _: 1.0,
        observe=lambda state: state.time,
        apply_action=apply,
        completed=lambda state: state.body("tool").xpos[0] > 0.011,
        output=tmp_path / "episode",
        policy_id="trial",
        seed=0,
        settled=True,
    )
    assert decision_steps == [0, 3]
    assert result.completion == "PASS"
    assert result.first_body == "tool" and result.first_observed.step == 5
    trace = load(tmp_path / "episode")
    assert trace.samples["completed"].to_pylist() == [False] * 6 + [True]
    assert trace.samples["tool.x"][5].as_py() == pytest.approx(0.01)


def test_bad_body_or_callback_fails_at_setup(slider):
    model, data, task = slider
    options = dict(policy_id="test", seed=0, settled=True)
    with pytest.raises(ValueError, match="completed"):
        MujocoRecorder(model, data, task, **options, released=lambda _: True)
    unknown = Task(steps=7, completion_id="a", protected=(MotionLimit("absent"),))
    with pytest.raises(ValueError, match="protected body 'absent'"):
        MujocoRecorder(model, data, unknown, **options, completed=lambda _: True)
