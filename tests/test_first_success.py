"""Explicit first-success endpoints in a simulator that remains live."""

import json
from dataclasses import replace

import pytest

from faultline_robotics import (
    Context,
    EpisodeEnd,
    MotionLimit,
    Outcome,
    Task,
    TaskRecorder,
    compare,
    load,
    save,
    score,
)

TASK = Task(13, "placed", (MotionLimit("cup"),), control_interval=4, stop_on_success=True)
START = Context("test-sim", "1", "cpu", "scene", "reset", 1, "policy")
STILL = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


def record(last, yes=(), *, task=TASK, unknown=(), skip=(), bump=()):
    rec = TaskRecorder(task, settled=True, source="test")
    for i in range(last + 1):
        if i in skip:
            continue
        pose = ((0.02, 0, 0), STILL[1]) if i in bump else STILL
        rec.capture(i, completed=None if i in unknown else i in yes, poses={"cup": pose})
    return rec


@pytest.mark.parametrize(
    ("last", "yes", "expected", "verdict"),
    [
        (4, [0, 4], 4, "PASS"),
        (8, [1, 2, 3, 6, 8], 8, "PASS"),
        (12, [0, 2, 3, 7, 12], 12, "PASS"),
        (12, [1, 2, 3, 5, 6, 7, 9, 10, 11], None, "FAIL"),
        (8, [], None, "INSUFFICIENT_DATA"),
        (6, [6], None, "INSUFFICIENT_DATA"),
        (0, [0], None, "INSUFFICIENT_DATA"),
        (8, [4, 8], 4, "INSUFFICIENT_DATA"),
    ],
)
def test_first_success_is_the_first_eligible_control(last, yes, expected, verdict):
    recorder = record(last, yes)
    assert recorder.success_step == expected
    assert score(recorder.finish()).verdict == verdict


def test_unknown_signals_outside_the_requested_windows_do_not_imply_success():
    unknown = set(range(9)) - {4, 8}
    result = score(record(8, [8], unknown=unknown).finish())
    assert result.verdict == Outcome.PASS
    no_evidence = score(record(8, [8], unknown=unknown | {4}).finish())
    assert no_evidence.completion == Outcome.INSUFFICIENT_DATA
    assert "missing task completion signal" in no_evidence.issues


def test_control_rate_success_does_not_hide_a_physics_step_excursion():
    report = score(record(8, [8], bump=[5]).finish())
    assert report.completion == Outcome.PASS and report.constraint == Outcome.FAIL
    assert report.first_observed.step == 5
    assert score(record(8, [8], skip=[5]).finish()).verdict == Outcome.INSUFFICIENT_DATA


@pytest.mark.parametrize(
    ("hold", "positives", "expected"),
    [
        (3, [1, 2, 3, 4], 4),
        (3, [1, 2, 3, 6, 7, 8], 8),
        (3, [2, 4, 6, 7, 8], 8),
        (4, [0, 1, 2, 3, 5, 6, 7, 8], 8),
        (5, list(range(9)), 8),
        (8, list(range(9)), 8),
    ],
)
def test_first_success_uses_the_full_physics_hold_window(hold, positives, expected):
    task = replace(TASK, hold_steps=hold)
    recorder = record(expected, positives, task=task)
    assert recorder.success_step == expected
    assert score(recorder.finish()).verdict == Outcome.PASS


def test_first_success_loaded_in_a_new_format_without_weakening_fixed_tasks(tmp_path):
    one, two = tmp_path / "a", tmp_path / "b"
    trace = record(4, [4]).finish()
    START.save(trace, one)
    meta = json.loads((one / "manifest.json").read_text())
    assert meta["schema"] == "faultline.trace/4" and "end" not in meta
    assert meta["scenario"]["steps"] == 13
    assert score(load(one)).verdict == Outcome.PASS
    fixed = replace(TASK, stop_on_success=False)
    START.save(record(4, [4], task=fixed).finish(), two)
    assert score(load(two)).verdict == Outcome.INSUFFICIENT_DATA
    assert compare(one, two)["paired"] == 0
    old = json.loads((two / "manifest.json").read_text())
    assert "stop_on_success" not in old["scenario"] and old["schema"] == "faultline.trace/2"


def test_unequal_success_times_match_but_unequal_budgets_do_not(tmp_path):
    START.save(record(4, [4]).finish(), tmp_path / "before")
    START.save(record(8, [8]).finish(), tmp_path / "after")
    report = compare(tmp_path / "before", tmp_path / "after")
    assert report["paired"] == 1
    assert report["cases"][0]["candidate"]["planned_samples"] == 13
    START.save(record(8, [8], task=replace(TASK, steps=17)).finish(), tmp_path / "other")
    assert compare(tmp_path / "before", tmp_path / "other")["paired"] == 0


@pytest.mark.parametrize(
    "kw", [{"stop_on_success": 1}, {"early_success_key": "flag"}, {"steps": 12}]
)
def test_incompatible_first_success_contracts(kw):
    with pytest.raises(ValueError):
        replace(TASK, **kw)


def test_no_terminal_bypass_or_schema_downgrade(tmp_path):
    recorder = record(4, [4])
    with pytest.raises(ValueError):
        recorder.finish(end=EpisodeEnd(4, True, False, True))
    path = tmp_path / "test"
    save(recorder.finish(), path)
    file = path / "manifest.json"
    value = json.loads(file.read_text())
    for change in [
        dict(schema="faultline.trace/2"),
        dict(end=None),
        dict(scenario={**value["scenario"], "stop_on_success": False}),
    ]:
        file.write_text(json.dumps({**value, **change}))
        with pytest.raises(ValueError):
            load(path)
