"""An apparent fix needs the same start and complete recording files."""

import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from faultline_robotics import Context, compare, score
from faultline_robotics.demo import example
from faultline_robotics.reporting import junit


def assert_no_improvement(result, reason):
    assert result["verdict"] == "INSUFFICIENT_DATA"
    assert result["counts"]["improved"] == 0
    invalid = [case for case in result["cases"] if case["change"] == "inconclusive"]
    assert len(invalid) == 1
    assert invalid[0]["problem"] == reason
    assert invalid[0]["improvements"] == []


def test_conflicting_contexts_block_an_otherwise_successful_fix(tmp_path):
    pytest.importorskip("mujoco")
    from faultline_robotics import regression

    before, after = tmp_path / "bump", tmp_path / "lift"
    regression.record("bump", before)
    regression.rerun(before, controller="lift", output=after)
    assert compare(before, after)["counts"]["improved"] == 1
    (after / "context.json").write_text("{}")
    result = compare(before, after)
    assert result["paired"] == 0
    assert_no_improvement(result, "Conflicting execution contexts")


def test_identical_first_poses_do_not_override_different_integration_states(tmp_path):
    mj = pytest.importorskip("mujoco")
    from faultline_robotics import regression, sim

    model = mj.MjModel.from_xml_string(sim.TABLETOP)
    data = mj.MjData(model)
    assert sim._settle(model, data, 500)
    before, after = tmp_path / "bump", tmp_path / "lift"
    baseline = regression._record(model, "bump", sim.integration_state(model, data), before)
    # A different simulation clock is invisible in the recorded step-zero poses.
    data.time += 1.0
    candidate = regression._record(model, "lift", sim.integration_state(model, data), after)
    assert baseline.samples.slice(0, 1).equals(candidate.samples.slice(0, 1))
    assert score(baseline).verdict == "FAIL" and score(candidate).verdict == "PASS"
    result = compare(before, after, gate="regressions")
    assert result["paired"] == 0
    assert_no_improvement(result, "Initial state or seed differs")


@pytest.mark.parametrize("gate", ["all", "regressions"])
@pytest.mark.parametrize("member", ["manifest.json", "context.json", "states.parquet"])
def test_unreadable_case_blocks_a_suite_even_with_enough_other_pairs(tmp_path, member, gate):
    before, after = tmp_path / "baseline", tmp_path / "candidate"
    for case in ("control", "broken"):
        for folder, policy in ((before, "old"), (after, "new")):
            trace = example("transient" if case == "broken" and policy == "old" else "clean")
            context = Context("sim", "1", "cpu", "scene", case, 7, policy)
            context.save(trace, folder / case)
    assert compare(before, after)["counts"]["improved"] == 1
    (after / "broken" / member).write_bytes(b"\xff")
    result = compare(before, after, min_pairs=1, gate=gate, workers=2)
    assert result["paired"] == 1
    assert_no_improvement(result, "Cannot read recording data")
    assert str(tmp_path) not in json.dumps(result)
    suite = ElementTree.fromstring(junit(result))
    assert suite.find("testcase[@name='broken']/error") is not None


def test_filesystem_error_omits_machine_paths(tmp_path, monkeypatch):
    before, after = tmp_path / "before", tmp_path / "after"
    context = Context("sim", "1", "cpu", "scene", "reset", 5, "policy")
    context.save(example("bump"), before)
    context.save(example("clean"), after)
    read_text = Path.read_text

    def deny_one_file(path, *args, **kwargs):
        if path == after / "context.json":
            raise PermissionError(13, "Access denied", str(path))
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_one_file)
    result = compare(before, after)
    assert_no_improvement(result, "Cannot read recording data")
    assert str(tmp_path) not in json.dumps(result)
