"""Regression exports must preserve the original evidence and exercise fresh actions."""

import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import pytest

from faultline_robotics import Outcome, load, score
from faultline_robotics.cli import main
from faultline_robotics.controllers import lift

mj = pytest.importorskip("mujoco")
from faultline_robotics import regression, sim  # noqa: E402


@pytest.fixture
def bump(tmp_path):
    path = tmp_path / "bump"
    regression.record("bump", path)
    return path


def test_same_start_new_actions(bump, tmp_path, monkeypatch):
    test = tmp_path / "test"
    original = load(bump)
    test_file = regression.export_test(bump, test)
    assert set(test.iterdir()) == {test / "start.json", test_file}
    # An exported test has to work without the original run or a fresh settle.
    bump.rename(tmp_path / "moved")
    monkeypatch.setattr(sim, "_settle", lambda *_: pytest.fail("re-settled the scene"))
    before = regression.rerun(test, output=tmp_path / "before")
    after = regression.rerun(test, controller="lift", output=tmp_path / "after")
    assert before.samples.equals(original.samples)
    assert score(before) == score(original)
    assert score(before).constraint == Outcome.FAIL
    assert score(before).completion == score(after).completion == Outcome.PASS
    assert score(after).verdict == Outcome.PASS
    assert before.samples.slice(0, 1).equals(after.samples.slice(0, 1))
    assert before.samples["target_z"][100] != after.samples["target_z"][100]
    assert before.scenario == after.scenario
    for directory in [test, tmp_path / "before", tmp_path / "after"]:
        spec = json.loads((directory / "start.json").read_text())
        state = np.array(spec["initial_state"])
        assert state.size == mj.mj_stateSize(
            mj.MjModel.from_xml_string(sim.TABLETOP), sim.STATE
        )
        if directory == test:
            reference = state.tobytes()
        else:
            assert state.tobytes() == reference


def test_lift_waits_for_clearance():
    grip = (-0.16, 0, 0.17)
    goal = (0.16, 0, 0.025)
    target = (-0.16, 0, 0.11)
    blocked = lift(target, (0, 0, 0.05), grip, goal, True)
    clear = lift(target, (0, 0, 0.025), grip, goal, True)
    assert blocked[0] == grip[0] < clear[0]
    assert blocked[2] > grip[2]


@pytest.mark.parametrize(
    "field", ["initial_state", "scenario", "engine", "scene_sha256", "schema"]
)
def test_edited_start_rejected_before_stepping(bump, field):
    file = bump / "start.json"
    spec = json.loads(file.read_text())
    if field == "initial_state":
        spec[field][-1] += 1e-12
    elif field == "scenario":
        spec[field]["max_displacement"] = 1.0
    elif field == "engine":
        spec[field]["mujoco"] = "0.0"
    else:
        spec[field] = "different"
    file.write_text(json.dumps(spec))
    with patch.object(mj, "mj_step", side_effect=AssertionError), pytest.raises(ValueError):
        regression.rerun(bump)


def test_incompatible_scene_rejected(bump, monkeypatch):
    monkeypatch.setattr(sim, "TABLETOP", sim.TABLETOP.replace('mass="0.1"', 'mass="0.2"'))
    with pytest.raises(ValueError, match="incompatible"):
        regression.rerun(bump)


@pytest.mark.parametrize("problem", ["missing", "truncated", "wrong trajectory"])
def test_export_requires_reproducible_evidence(bump, tmp_path, problem):
    destination = tmp_path / "test"
    trace = load(bump)
    if problem == "missing":
        (bump / "start.json").unlink()
    elif problem == "truncated":
        pq.write_table(trace.samples.slice(0, 200), bump / "states.parquet")
    else:
        different = sim.simulate("clean")
        pq.write_table(different.samples, bump / "states.parquet")
    with pytest.raises(ValueError):
        regression.export_test(bump, destination)
    assert not destination.exists()


def test_rerun_cli_exit_codes(bump, tmp_path, capsys):
    test = str(tmp_path / "test")
    assert main(["export-test", str(bump), test]) == 0
    capsys.readouterr()
    for case, code, verdict in [("bump", 1, "FAIL"), ("lift", 0, "PASS"), ("miss", 1, "FAIL")]:
        args = ["rerun", test, str(tmp_path / f"run-{case}"), "--controller", case, "--json"]
        assert main(args) == code
        assert json.loads(capsys.readouterr().out)["verdict"] == verdict
    # A simulator fault produces an inconclusive scored recording.
    with patch.object(sim, "_valid", return_value=False):
        assert main(["rerun", test, str(tmp_path / "invalid"), "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["verdict"] == "INSUFFICIENT_DATA"
    # An unreadable test produces a diagnostic with no report.
    (Path(test) / "start.json").unlink()
    assert main(["rerun", test, str(tmp_path / "bad"), "--json"]) == 2
    output = capsys.readouterr()
    assert not output.out and "start.json" in output.err


def test_refuse_to_overwrite_existing_files(bump, tmp_path):
    dest = tmp_path / "test"
    regression.export_test(bump, dest)
    with pytest.raises(FileExistsError):
        regression.export_test(bump, dest)
    with pytest.raises(FileExistsError):
        regression.rerun(dest, controller="lift", output=bump)
    assert score(load(bump)).verdict == Outcome.FAIL


def test_pytest_exports_can_run_together(bump, tmp_path, monkeypatch):
    first = regression.export_test(bump, tmp_path / "one")
    second = regression.export_test(bump, tmp_path / "two")
    assert first.name != second.name
    check = runpy.run_path(str(first))["test_transfer"]
    monkeypatch.delenv("FAULTLINE_CONTROLLER", raising=False)
    with pytest.raises(AssertionError, match="displacement_m"):
        check()
    monkeypatch.setenv("FAULTLINE_CONTROLLER", "lift")
    check()
