import json
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from faultline_robotics import Recorder, Scenario, load, save, score
from faultline_robotics.cli import main
from faultline_robotics.demo import example
from faultline_robotics.scoring import Outcome

PASS, FAIL, UNKNOWN = Outcome.PASS, Outcome.FAIL, Outcome.INSUFFICIENT_DATA


def change(trace, column, index, value):
    table = trace.samples
    values = table[column].to_pylist()
    values[index] = value
    field = table.schema.field(column)
    updated = table.set_column(
        table.schema.get_field_index(column), field, pa.array(values, type=field.type)
    )
    return replace(trace, samples=updated)


@pytest.mark.parametrize(
    "case,goal,constraint,rule",
    [
        ("clean", PASS, PASS, None),
        ("bump", PASS, FAIL, "displacement_m"),
        ("transient", PASS, FAIL, "displacement_m"),
        ("miss", FAIL, PASS, None),
        ("tip", PASS, FAIL, "rotation_rad"),
        ("missing", PASS, UNKNOWN, None),
    ],
)
def test_golden(tmp_path, case, goal, constraint, rule):
    trace = example(case)
    result = score(trace)
    assert (result.completion, result.constraint) == (goal, constraint)
    if rule:
        assert result.first_observed.rule == rule
        assert result.first_observed.step == 42
    else:
        assert result.first_observed is None
    save(trace, tmp_path / case)
    assert score(load(tmp_path / case)) == result
    with pytest.raises(FileExistsError):
        save(trace, tmp_path / case)


def test_between_actions():
    trace = example("transient")
    coarse = trace.samples.take(list(range(0, 101, trace.scenario.control_interval)))
    assert coarse["neighbor_y"].to_pylist() == [0.05] * 6
    assert score(replace(trace, samples=coarse)).verdict == UNKNOWN
    assert score(trace).first_observed.step == 42


@pytest.mark.parametrize(
    "column,value",
    [
        ("neighbor_x", float("nan")),
        ("neighbor_y", float("inf")),
        ("neighbor_qw", 0.0),
        ("neighbor_qx", None),
        ("target_y", None),
        ("released", None),
        ("step", 19),
        ("step", None),
    ],
)
def test_incomplete_cannot_pass(column, value):
    assert score(change(example("clean"), column, 20, value)).verdict == UNKNOWN


def test_truncation_preserves_known_failure():
    for case, expected in [("clean", UNKNOWN), ("bump", FAIL)]:
        trace = example(case)
        result = score(replace(trace, samples=trace.samples.slice(0, 60)))
        assert result.completion == UNKNOWN
        assert result.verdict == expected
        assert result.issues


def test_baseline_missing_or_unsettled():
    trace = example("clean")
    assert score(replace(trace, settled=False)).verdict == UNKNOWN
    assert score(replace(trace, samples=trace.samples.slice(1))).verdict == UNKNOWN
    assert score(replace(trace, samples=trace.samples.slice(0, 0))).verdict == UNKNOWN


@pytest.mark.parametrize(
    "column,case,rule",
    [("neighbor_x", "tip", "rotation_rad"), ("neighbor_qw", "bump", "displacement_m")],
)
def test_missing_baseline_blocks_a_pass_but_preserves_other_motion(column, case, rule):
    assert score(change(example("clean"), column, 0, None)).constraint == UNKNOWN
    result = score(change(example(case), column, 0, None))
    assert result.constraint == FAIL
    assert (result.first_observed.rule, result.first_observed.step) == (rule, 42)


def test_orientation_sign_and_threshold():
    trace = change(example("clean"), "neighbor_qw", 40, -1)
    assert score(trace).constraint == PASS
    exact = change(trace, "neighbor_z", 40, trace.scenario.max_displacement)
    assert score(exact).constraint == PASS


def test_both_fail_and_final_pose_alone_is_inadequate():
    trace = change(example("tip"), "released", 99, False)
    result = score(trace)
    assert result.constraint == result.completion == FAIL
    assert score(change(example("clean"), "target_z", 98, 0.1)).completion == FAIL


@pytest.mark.parametrize("offset,expected", [(-1, PASS), (0, FAIL)])
def test_goal_window_left_boundary(offset, expected):
    trace = example("clean")
    start = trace.scenario.steps - trace.scenario.hold_steps
    assert score(change(trace, "target_z", start + offset, 0.1)).completion == expected


def test_displacement_wins_a_same_step_tie():
    trace = example("tip")
    assert score(trace).first_observed.rule == "rotation_rad"
    result = score(change(trace, "neighbor_z", 42, 0.1))
    assert result.first_observed.step == 42
    assert result.first_observed.rule == "displacement_m"


def test_buffer_reuse():
    position = np.zeros(3)
    recorder = Recorder(
        Scenario(steps=3, goal=(0, 0, 0), hold_steps=1), settled=True, source="test"
    )
    for i in range(3):
        position[0] = 0.05 if i == 1 else 0.0
        recorder.capture(
            i,
            target_xyz=(0, 0, 0),
            released=True,
            neighbor_xyz=position,
            neighbor_wxyz=(1, 0, 0, 0),
        )
    assert score(recorder.finish()).first_observed.step == 1


@pytest.mark.parametrize(
    "override,reason",
    [
        ({"control_interval": 0}, "positive integers"),
        ({"hold_steps": 3}, "complete hold window"),
        ({"goal": (0, 0)}, "three-coordinate goal"),
        ({"max_rotation": 3.2}, "timestep or tolerance"),
        ({"target": "neighbor"}, "distinct body names"),
    ],
)
def test_invalid_scenario(override, reason):
    scenario = Scenario(steps=3, goal=(0, 0, 0), hold_steps=1)
    with pytest.raises(ValueError, match=reason):
        replace(scenario, **override)


@pytest.mark.parametrize(
    "step,rotation,reason",
    [(0.5, (1, 0, 0, 0), "nonnegative integer"), (0, (1, 0, 0), "4 coordinates")],
)
def test_recorder_rejects_invalid_sample_without_appending(step, rotation, reason):
    recorder = Recorder(example("clean").scenario, settled=True, source="test")
    with pytest.raises(ValueError, match=reason):
        recorder.capture(
            step, target_xyz=None, released=None, neighbor_xyz=None, neighbor_wxyz=rotation
        )
    assert recorder.finish().samples.num_rows == 0


def test_v1_parquet_layout(tmp_path):
    save(example("clean"), tmp_path / "episode")
    schema = pq.read_schema(tmp_path / "episode" / "states.parquet")
    assert schema.names == [
        "step",
        "released",
        "target_x",
        "target_y",
        "target_z",
        "neighbor_x",
        "neighbor_y",
        "neighbor_z",
        "neighbor_qw",
        "neighbor_qx",
        "neighbor_qy",
        "neighbor_qz",
    ]
    assert schema.types == [pa.int64(), pa.bool_()] + [pa.float64()] * 10


@pytest.mark.parametrize("mutation", ["swap", "missing", "extra", "wrong-type"])
def test_incompatible_parquet_is_rejected_before_scoring(tmp_path, capsys, mutation):
    path = tmp_path / "episode"
    save(example("transient"), path)
    states = path / "states.parquet"
    table = pq.read_table(states)
    if mutation == "swap":
        # Both columns are float64, so checking types alone would miss this.
        names = table.column_names
        target, neighbor = names.index("target_x"), names.index("neighbor_x")
        names[target], names[neighbor] = names[neighbor], names[target]
        table = table.select(names)
    elif mutation == "missing":
        table = table.drop(["neighbor_qz"])
    elif mutation == "extra":
        table = table.append_column("neighbor2_x", table["neighbor_x"])
    else:
        index = table.schema.get_field_index("step")
        table = table.set_column(index, "step", table["step"].cast(pa.int32()))
    pq.write_table(table, states)
    with pytest.raises(ValueError, match="Incompatible states.parquet schema"):
        load(path)
    assert main(["rescore", str(path), "--json"]) == 2
    assert capsys.readouterr().out == ""


def test_invalid_manifest(tmp_path):
    path = tmp_path / "episode"
    save(example("clean"), path)
    manifest = path / "manifest.json"
    original = json.loads(manifest.read_text())
    for bad in [
        dict(original, schema="future"),
        dict(original, settled="true"),
        dict(original, scenario=dict(original["scenario"], max_rotation=float("nan"))),
        dict(original, scenario={"goal": [0, 0, 0], "steps": 101}),
    ]:
        manifest.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load(path)
        assert main(["rescore", str(path)]) == 2


@pytest.mark.parametrize("case,code", [("clean", 0), ("transient", 1), ("missing", 2)])
def test_cli(tmp_path, capsys, case, code):
    path = str(tmp_path / "example")
    assert main(["demo", case, path]) == 0
    assert main(["inspect", path]) == 0
    capsys.readouterr()
    assert main(["rescore", path, "--json"]) == code
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == score(example(case)).verdict


def test_installed_demo_shows_a_transient_and_the_fix(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["demo"]) == 0
    output = capsys.readouterr().out
    assert "Synthetic tabletop comparison" in output
    assert output.index("Gate FAIL  |  compare exits 1") < output.index(
        "Gate PASS  |  compare exits 0"
    )
    assert "The first failure is expected" in output
    assert "step 42" in output and "25 mm" in output and "10 mm" in output
    folder = tmp_path / "faultline-demo"
    report = json.loads((folder / "report" / "comparison.json").read_text())
    assert report["verdict"] == "PASS" and report["counts"]["improved"] == 1
    before = report["cases"][0]["baseline"]
    assert before["first_observed"]["step"] == 42
    assert before["last_mm"] == 0
    assert (folder / "report" / "index.html").is_file()
    assert score(load(folder / "before")).verdict == FAIL
    assert score(load(folder / "after")).verdict == PASS


def test_pair_opens_on_the_failure_and_switches_to_the_saved_fix(tmp_path):
    folder = tmp_path / "pair"
    assert main(["demo", "pair", str(folder)]) == 0
    page = (folder / "index.html").read_text(encoding="utf-8")
    assert "connect-src 'none'" in page
    data = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["example"]["choices"] == ["Regression", "Fix"]
    assert data["example"]["alternative"] == json.loads(
        (folder / "report/comparison.json").read_text()
    )
    regression = json.loads((folder / "regression/comparison.json").read_text())
    assert data["report"] == regression
    assert regression["verdict"] == FAIL and regression["counts"]["regressed"] == 1
    row = regression["cases"][0]
    assert row["baseline"]["verdict"] == PASS and row["candidate"]["completion"] == PASS
    assert row["candidate"]["constraint"] == FAIL
    event = row["candidate"]["first_observed"]
    assert event["step"] == 42 and event["value"] == pytest.approx(0.025)
    assert event["limit"] == 0.01 and row["candidate"]["last_mm"] == 0


def test_demo_does_not_report_success_if_the_regression_disappears(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("faultline_robotics.demo.example", lambda _: example("clean"))
    assert main(["demo", "pair", str(tmp_path / "pair")]) == 2
    assert "Demo check failed" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("base", "candidate", "expected", "change"),
    [("after", "before", 1, "regressed"), ("before", "after", 0, "improved")],
)
def test_demo_comparison_uses_real_gate_codes(tmp_path, base, candidate, expected, change):
    folder, output = tmp_path / "pair", tmp_path / "review"
    assert main(["demo", "pair", str(folder)]) == 0
    assert (
        main(["compare", str(folder / base), str(folder / candidate), "--out", str(output)])
        == expected
    )
    result = json.loads((output / "comparison.json").read_text())
    assert result["gate"] == "all" and result["counts"][change] == 1
    assert ("<failure" in (output / "junit.xml").read_text()) == bool(expected)


def test_demo_respects_existing_directories(tmp_path, capsys):
    dest = tmp_path / "comparison"
    dest.mkdir()
    assert main(["demo", "pair", str(dest)]) == 2
    assert list(dest.iterdir()) == []
    assert str(dest) in capsys.readouterr().err
    assert main(["demo", "pair", str(tmp_path / "fresh")]) == 0


def test_single_demo_still_requires_an_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["demo", "clean"])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_rescore_distinguishes_inconclusive_trace_from_unreadable_input(tmp_path, capsys):
    path = tmp_path / "episode"
    save(example("missing"), path)
    args = ["rescore", str(path), "--json"]
    assert main(args) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == UNKNOWN

    (path / "states.parquet").unlink()
    assert main(args) == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "Cannot process recording" in output.err


def test_simulator_dependency_is_optional(tmp_path, monkeypatch, capsys):
    import sys

    import faultline_robotics

    monkeypatch.delattr(faultline_robotics, "regression", raising=False)
    monkeypatch.delitem(sys.modules, "faultline_robotics.regression", raising=False)
    monkeypatch.setitem(sys.modules, "mujoco", None)
    path = tmp_path / "recording"
    assert main(["simulate", "clean", str(path)]) == 2
    assert ".[sim]" in capsys.readouterr().err
    assert not path.exists()
    assert main(["demo", "clean", str(path)]) == 0
    assert main(["rescore", str(path)]) == 0
