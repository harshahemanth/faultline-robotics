"""Exercise upright rescoring outside a simulator, including exported CI evidence."""

import json
import math
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from faultline_robotics import Context, EpisodeEnd, MotionLimit, Task, TaskRecorder
from faultline_robotics.cli import main


@pytest.fixture
def bottles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = Task(
        steps=6, control_interval=5, completion_id="placed", protected=(MotionLimit("bottle"),)
    )
    for policy in ("spin", "tip"):
        recorder = TaskRecorder(task, source="fixture", settled=True)
        for step in range(task.steps):
            # Both controllers spin the bottle. Only one tips it between actions.
            quat = (1, 0, 0, 0) if step == 0 else (0, 0, 0, 1)
            if policy == "tip" and step == 3:
                quat = (math.cos(0.25), math.sin(0.25), 0, 0)
            recorder.capture(step, completed=True, poses={"bottle": ((0, 0, 0), quat)})
        Context("fixture", "1", "cpu", "scene", "start", 0, policy).save(
            recorder.finish(), Path(policy)
        )
    return ["--upright", "bottle", "0.2"]


def test_rescore_only_relaxes_yaw_when_explicitly_requested(bottles, capsys):
    assert main(["rescore", "spin"]) == 1
    assert "rotation_rad" in capsys.readouterr().out
    assert main(["rescore", "spin", *bottles, "--json"]) == 0
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert [item["rule"] for item in checks] == ["displacement_m", "tilt_rad"]
    assert checks[1]["local_up"] == [0, 0, 1]
    assert main(["inspect", "tip", *bottles]) == 0
    result = capsys.readouterr().out
    assert "bottle tilt_rad = 0.5 > 0.2" in result
    assert "step 3" in result
    assert main(["rescore", "tip", *bottles]) == 1
    assert main(["rescore", "spin"]) == 1


def test_compare_reports_the_new_transient_tilt(bottles, capsys):
    args = ["compare", "spin", "tip", "--gate", "regressions"]
    assert main(args) == 0  # Both already violate the full rotation rule.
    capsys.readouterr()
    assert main([*args, *bottles]) == 1
    assert "tilt 0.5 rad > 0.2 rad" in capsys.readouterr().out
    assert main([*args, *bottles, "--out", "report", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    case = result["cases"][0]
    assert case["first_new_motion"]["step"] == 3
    assert case["first_new_motion"]["rule"] == "tilt_rad"
    assert case["candidate"]["checks"][1]["last"] == 0.0
    root = Path("report")
    assert json.loads((root / "comparison.json").read_text()) == result
    html = (root / "index.html").read_text()
    payload = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert payload["report"] == result
    assert "tilt 0.5 rad &gt; 0.2 rad" in (root / "summary.md").read_text()
    failure = ET.parse(root / "junit.xml").find("testcase/failure")
    assert "tilt 0.5 rad > 0.2 rad" in failure.attrib["message"]


@pytest.mark.parametrize("limit", ["nan", "inf", "0", "-1", "4", "20deg"])
def test_invalid_upright_configuration_cannot_pass(bottles, capsys, limit):
    assert main(["rescore", "spin", "--upright", "bottle", limit, "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.err and not captured.out


def test_tilt_regression_survives_different_verified_endings(tmp_path, capsys):
    task = Task(
        steps=16,
        control_interval=5,
        hold_steps=2,
        completion_id="placed",
        protected=(MotionLimit("bottle"),),
        early_success_key="is_success",
    )
    for policy, last in (("spin", 10), ("tip", 5)):
        recorder = TaskRecorder(task, source="fixture", settled=True)
        for step in range(last + 1):
            quat = (1, 0, 0, 0) if step == 0 else (0, 0, 0, 1)
            if policy == "tip" and step == 3:
                quat = (math.cos(0.25), math.sin(0.25), 0, 0)
            recorder.capture(
                step, completed=step >= last - 1, poses={"bottle": ((0, 0, 0), quat)}
            )
        end = EpisodeEnd(last, terminated=True, truncated=False, success=True)
        Context("fixture", "1", "cpu", "scene", "start", 0, policy).save(
            recorder.finish(end=end), tmp_path / policy
        )

    before, after = str(tmp_path / "spin"), str(tmp_path / "tip")
    flags = ["--upright", "bottle", "0.2", "--json"]
    assert main(["rescore", after, *flags]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["end"]["step"] == 5 and result["planned_samples"] == 16
    assert result["completion"] == "PASS" and result["constraint"] == "FAIL"
    assert main(["compare", before, after, *flags]) == 1
    case = json.loads(capsys.readouterr().out)["cases"][0]
    assert case["baseline"]["end"]["step"] == 10
    assert case["candidate"]["end"]["step"] == 5
    assert case["baseline"]["completion"] == case["candidate"]["completion"] == "PASS"
    assert case["first_new_motion"]["rule"] == "tilt_rad"
    assert case["first_new_motion"]["step"] == 3


def test_unsupported_recordings_never_silently_ignore_the_override(bottles, capsys):
    libero = Path(__file__).resolve().parents[1] / "examples/libero/3.3.7"
    assert main(["rescore", str(libero / "A/reset-03"), *bottles]) == 2
    assert "Task recording with poses" in capsys.readouterr().err
    assert main(["compare", str(libero / "A"), str(libero / "B"), *bottles, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "INSUFFICIENT_DATA"


def test_bottle_example_matches_the_physical_hinge(tmp_path, monkeypatch, capsys):
    mj = pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[1]
    example = runpy.run_path(str(root / "examples/upright.py"))
    monkeypatch.chdir(tmp_path)
    # This fixture has a single lean joint. Use its independent physical
    # angle as a reference for Faultline's quaternion-derived measurement.
    native_step = mj.mj_step
    angles = []

    def observe_step(model, data):
        native_step(model, data)
        angles.append(abs(float(data.joint("lean").qpos[0])))

    monkeypatch.setattr(mj, "mj_step", observe_step)
    folder = Path("runs/bottle")
    assert example["run"](folder) == 1
    assert len(angles) == 2000 and max(angles[:1000]) < 1e-10
    first = next(i for i, angle in enumerate(angles[1000:], start=1) if angle > 0.2)
    report = json.loads((folder / "report/comparison.json").read_text())
    case = report["cases"][0]
    assert case["baseline"]["completion"] == case["candidate"]["completion"] == "PASS"
    assert case["first_new_motion"]["step"] == first
    assert case["first_new_motion"]["value"] == pytest.approx(angles[1000 + first - 1])
    tilt = case["candidate"]["checks"][1]
    assert tilt["peak"] == pytest.approx(max(angles)) and tilt["last"] < 0.001
    capsys.readouterr()
    guide = (root / "docs/tasks.md").read_text().split("## Allow spin and catch tilt")[1]
    exec(guide.split("```python\n")[1].split("```")[0], {})
    assert capsys.readouterr().out.strip() == "PASS\nFAIL tilt_rad"
