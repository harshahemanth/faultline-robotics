"""Fixed-clock tasks with a native completion signal and named motion checks."""

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from faultline_robotics import (
    Context,
    MotionLimit,
    Outcome,
    Recorder,
    Scenario,
    Task,
    TaskRecorder,
    compare,
    load,
    save,
    score,
)
from faultline_robotics.cli import main
from faultline_robotics.evidence import inspect_episode
from faultline_robotics.reporting import junit, markdown, save_report

MILK = MotionLimit("milk", 0.01, 0.2)
GLASS = MotionLimit("glass", 0.005, 0.1)
TASK = Task(steps=7, completion_id="open-v1", protected=(MILK, GLASS), hold_steps=2)
START = Context("physics", "1", "cpu", "scene", "start", 42, "controller")
STILL = ((0, 0, 0), (1, 0, 0, 0))
MOVE = ((0.012, 0, 0), STILL[1])
TIP = (STILL[0], (math.cos(0.3), 0, 0, math.sin(0.3)))
UNKNOWN = Outcome.INSUFFICIENT_DATA


@pytest.mark.parametrize("value", [True, False])
def test_numpy_settle_checks_become_plain_booleans_only_when_recording(tmp_path, value):
    settled = np.bool_(value)
    scenario = Scenario(steps=11, goal=(0, 0, 0))
    assert Recorder(scenario, settled=settled, source="test").finish().settled is value
    trace = episode(settled=settled)
    assert trace.settled is value
    assert score(trace).verdict == ("PASS" if value else UNKNOWN)
    save(trace, tmp_path / "run")
    assert load(tmp_path / "run").settled is value
    # The on-disk flag must still be a boolean, never a numeric success bit.
    manifest = tmp_path / "run" / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "settled": int(value)}))
    with pytest.raises(ValueError, match="Invalid trace metadata"):
        load(tmp_path / "run")


@pytest.mark.parametrize("value", [1, 0.0, "false", None, np.array(True), np.array([False])])
def test_settle_input_rejects_non_boolean_values_before_capture(value):
    with pytest.raises(ValueError, match="settled.*boolean"):
        TaskRecorder(TASK, settled=value, source="test")


def episode(*, task=TASK, poses=None, signals=None, steps=None, settled=True):
    recorder = TaskRecorder(task, settled=settled, source="fixture")
    for step in range(task.steps) if steps is None else steps:
        sample = {limit.body: STILL for limit in task.protected}
        sample.update((poses or {}).get(step, {}))
        recorder.capture(step, completed=(signals or {}).get(step, step >= 5), poses=sample)
    return recorder.finish()


def paired(tmp_path, before, after, gate="regressions"):
    START.save(before, tmp_path / "before")
    replace(START, policy="candidate").save(after, tmp_path / "after")
    return compare(tmp_path / "before", tmp_path / "after", gate=gate)


@pytest.mark.parametrize("limits", [(), (MILK, MILK), ("milk",), (None,)])
def test_require_unique_protected_bodies(limits):
    with pytest.raises(ValueError):
        replace(TASK, protected=limits)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"completion_id": " "},
        {"steps": 2},
        {"hold_steps": 0},
        {"control_interval": True},
        {"dt": math.inf},
        {"dt": 0},
    ],
)
def test_reject_invalid_task(kwargs):
    with pytest.raises(ValueError):
        replace(TASK, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"body": "x\n"},
        {"max_displacement": float("nan")},
        {"max_displacement": -1},
        {"max_rotation": True},
        {"max_rotation": 3.15},
    ],
)
def test_reject_ambiguous_rule(kwargs):
    with pytest.raises(ValueError):
        replace(MILK, **kwargs)


def test_capture_copies_live_poses_and_preserves_absence():
    recorder = TaskRecorder(TASK, settled=True, source="sim")
    xyz = np.zeros(3)
    for step in range(TASK.steps):
        poses = {"milk": (xyz, STILL[1])}
        if step != 2:
            poses["glass"] = STILL
        recorder.capture(step, completed=np.bool_(step >= 5), poses=poses)
        xyz[0] += 0.001
    trace = recorder.finish()
    assert trace.samples["glass.x"].to_pylist()[2] is None
    assert trace.samples["milk.x"].to_pylist() == pytest.approx(np.arange(7) / 1000)
    result = score(trace)
    assert result.verdict == result.constraint == UNKNOWN
    assert result.completion == "PASS"
    assert all(check.outcome == "PASS" for check in result.checks if check.body == "milk")


def test_capture_rejects_unknown_names_and_nonboolean_success():
    recorder = TaskRecorder(TASK, settled=True, source="sim")
    with pytest.raises(ValueError, match="Unexpected"):
        recorder.capture(0, completed=True, poses={"glsas": STILL})
    with pytest.raises(ValueError, match="boolean"):
        recorder.capture(0, completed=float("nan"), poses={})


def test_task_round_trip_and_named_columns(tmp_path):
    path = tmp_path / "episode"
    original = episode(poses={2: {"milk": MOVE}, 4: {"glass": TIP}})
    save(original, path)
    assert json.loads((path / "manifest.json").read_text())["schema"] == "faultline.trace/2"
    pq.write_table(
        original.samples.select(original.samples.column_names[::-1]), path / "states.parquet"
    )
    recording = load(path)
    assert recording.scenario == original.scenario
    assert original.samples.equals(recording.samples)
    result = score(recording)
    assert (result.first_body, result.first_observed.step) == ("milk", 2)
    assert [
        (c.body, c.rule, c.first_observed.step) for c in result.checks if c.first_observed
    ] == [
        ("glass", "rotation_rad", 4),
        ("milk", "displacement_m", 2),
    ]
    assert all(c.last == pytest.approx(0) for c in result.checks)
    with pytest.raises(FileExistsError):
        save(original, path)


def test_required_parquet_fields_are_read_without_coercing_types(tmp_path):
    trace = episode(poses={3: {"milk": MOVE}})
    path = tmp_path / "recording"
    save(trace, path)
    required = pa.schema([field.with_nullable(False) for field in trace.samples.schema])
    data = trace.samples.cast(required)
    pq.write_table(data, path / "states.parquet")
    assert load(path).samples.equals(trace.samples)
    wrong = data.set_column(0, "step", data["step"].cast(pa.int32()))
    pq.write_table(wrong, path / "states.parquet")
    with pytest.raises(ValueError, match="schema"):
        load(path)


def test_inclusive_limits_canonical_order_and_quaternion_sign():
    pose = ((0.005, 0, 0), (-1, 0, 0, 0))
    clean = episode(poses={1: {"glass": pose, "milk": pose}})
    assert score(clean).verdict == "PASS"
    pose = ((0.009, 0, 0), TIP[1])
    result = score(episode(poses={1: {"milk": MOVE, "glass": pose}}))
    assert (result.first_body, result.first_observed.rule) == ("glass", "displacement_m")
    assert len([check for check in result.checks if check.outcome == "FAIL"]) == 3


@pytest.mark.parametrize(
    "signals,expected,step",
    [
        ({4: False}, "PASS", None),
        ({5: False}, "FAIL", 5),
        ({6: False}, "FAIL", 6),
        ({2: None}, UNKNOWN, None),
        ({5: None, 6: False}, "FAIL", 6),
    ],
)
def test_hold_uses_planned_window(signals, expected, step):
    result = score(episode(signals=signals))
    assert result.completion == result.verdict == expected
    assert result.completion_failed_step == step


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": []},
        {"steps": range(1, 7)},
        {"steps": range(6)},
        {"steps": [0, 1, 3, 4, 5, 6]},
        {"steps": [0, 1, 2, 2, 4, 5, 6]},
        {"settled": False},
        {"poses": {0: {"milk": None}}},
        {"poses": {2: {"milk": (None, STILL[1])}}},
        {"poses": {2: {"glass": ((math.nan, 0, 0), STILL[1])}}},
        {"poses": {3: {"glass": (STILL[0], (0, 0, 0, 0))}}},
    ],
)
def test_missing_or_invalid_evidence_cannot_pass(tmp_path, kwargs):
    bad = episode(**kwargs)
    assert score(bad).verdict == UNKNOWN
    result = paired(tmp_path, episode(), bad)
    assert result["verdict"] == UNKNOWN and result["paired"] == 0


def test_known_violation_survives_interruption_but_cannot_establish_a_fix(tmp_path):
    partial = episode(steps=[0, 1, 3, 4], poses={1: {"glass": TIP}, 3: {"milk": None}})
    result = score(partial)
    assert result.verdict == "FAIL" and result.first_observed.step == 1
    assert result.completion == UNKNOWN
    comparison = paired(tmp_path, partial, episode())
    assert comparison["verdict"] == UNKNOWN and comparison["counts"]["improved"] == 0


@pytest.mark.parametrize(
    "task",
    [
        replace(TASK, protected=(MILK,)),
        replace(TASK, protected=(MILK, replace(GLASS, max_rotation=0.6))),
        replace(TASK, completion_id="open-v2"),
        replace(TASK, hold_steps=1),
    ],
)
def test_rules_and_predicate_are_part_of_pair_identity(tmp_path, task):
    result = paired(tmp_path, episode(), episode(task=task))
    assert result["verdict"] == UNKNOWN
    assert "scoring rules" in result["cases"][0]["problem"]


def test_new_problem_is_detected_even_when_first_violation_does_not_change(tmp_path):
    before = episode(poses={1: {"glass": MOVE}})
    after = episode(poses={1: {"glass": MOVE}, 4: {"milk": TIP}})
    comparison = paired(tmp_path, before, after)
    row = comparison["cases"][0]
    assert row["baseline"]["first_observed"] == row["candidate"]["first_observed"]
    assert row["motion_changes"] == [
        {"body": "milk", "rule": "rotation_rad", "change": "regressed"}
    ]
    assert comparison["verdict"] == "FAIL"
    event = row["first_new_motion"]
    assert (event["body"], event["rule"], event["step"]) == ("milk", "rotation_rad", 4)
    assert event["seconds"] == 0.008 and event["control"] == 0
    assert "Candidate milk at 0.0080 s (step 4)" in markdown(comparison)
    assert "Candidate milk at 0.0080 s (step 4)" in junit(comparison)
    assert "milk rotation" in markdown(comparison)


def test_first_new_check_is_chosen_by_step_not_body_order(tmp_path):
    after = episode(poses={4: {"glass": MOVE}, 2: {"milk": TIP}})
    row = paired(tmp_path, episode(), after)["cases"][0]
    assert row["first_new_motion"] == row["candidate"]["first_observed"]
    assert row["first_new_motion"]["step"] == 2


def test_displacement_to_rotation_on_same_body_is_a_regression(tmp_path, capsys):
    before = episode(poses={2: {"glass": MOVE}})
    after = episode(poses={4: {"glass": TIP}}, task=replace(TASK, protected=(GLASS, MILK)))
    comparison = paired(tmp_path, before, after)
    row = comparison["cases"][0]
    assert comparison["verdict"] == "FAIL" and row["change"] == "regressed"
    assert row["regressions"] == row["improvements"] == ["constraint"]
    assert [change["change"] for change in row["motion_changes"]] == ["improved", "regressed"]
    assert ET.fromstring(junit(comparison)).get("failures") == "1"
    assert main(["rescore", str(tmp_path / "after"), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["first_body"] == "glass" and len(data["checks"]) == 4
    assert main(["inspect", str(tmp_path / "after")]) == 0
    assert "glass rotation_rad  FAIL at step 4" in capsys.readouterr().out
    save_report(comparison, tmp_path / "report")
    assert json.loads((tmp_path / "report/comparison.json").read_text()) == comparison
    checks = row["candidate"]["checks"]
    rotation = next(c for c in checks if c["rule"] == "rotation_rad" and c["body"] == "glass")
    assert [4, 0.6] in rotation["curve"]
    assert rotation["peak"] == pytest.approx(0.6)


def test_dropped_or_unknown_column_is_rejected(tmp_path):
    trace = episode()
    save(trace, tmp_path / "test")
    for bad in [
        trace.samples.drop(["milk.qx"]),
        trace.samples.append_column("extra", pa.array(range(7))),
    ]:
        pq.write_table(bad, tmp_path / "test/states.parquet")
        with pytest.raises(ValueError, match="schema"):
            load(tmp_path / "test")


def test_untrusted_names_do_not_change_html(tmp_path):
    name = "</script><img src=x onerror=alert(1)>"
    task = replace(TASK, protected=(MotionLimit(name),))
    result = paired(tmp_path, episode(task=task), episode(task=task, poses={2: {name: MOVE}}))
    save_report(result, tmp_path / "report")
    assert name not in (tmp_path / "report/index.html").read_text()
    assert name not in markdown(result)
    assert inspect_episode(tmp_path / "after").summary()["body"] == name
