"""Ending a recording early needs independent terminal and physics evidence."""

import json
from dataclasses import replace

import pyarrow as pa
import pytest

from faultline_robotics import (
    Context,
    EpisodeEnd,
    MotionLimit,
    Task,
    TaskRecorder,
    compare,
    load,
    save,
    score,
)
from faultline_robotics.cli import main

TASK = Task(
    steps=31,
    completion_id="hold-v1",
    protected=(MotionLimit("cup"),),
    control_interval=10,
    hold_steps=3,
    early_success_key="is_success",
)
END = EpisodeEnd(10, terminated=True, truncated=False, success=True)
START = Context("physics", "1", "cpu", "scene", "start", 7, "controller")
UNKNOWN = "INSUFFICIENT_DATA"


def recorded(*, task=TASK, last=10, end=END, signals=None, bump=None, missing=None):
    recorder = TaskRecorder(task, settled=True, source="fixture")
    for step in range(last + 1):
        if step == missing:
            continue
        pose = ((0.025 if step == bump else 0.0, 0, 0), (1, 0, 0, 0))
        recorder.capture(
            step, completed=(signals or {}).get(step, step >= last - 2), poses={"cup": pose}
        )
    return recorder.finish(end=end)


def test_terminal_round_trip_keeps_the_planned_budget(tmp_path, capsys):
    path = tmp_path / "short"
    save(recorded(), path)
    assert json.loads((path / "manifest.json").read_text())["schema"] == "faultline.trace/3"
    trace = load(path)
    assert trace.scenario == TASK and trace.end == END
    assert len(trace.samples) == 11 and score(trace).verdict == "PASS"
    assert main(["rescore", str(path)]) == 0
    output = capsys.readouterr().out
    assert "11/31" in output and "terminated at step 10" in output
    assert main(["rescore", str(path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["end"]["step"] == 10 and result["end"]["success"] is True
    assert result["planned_samples"] == 31 and result["early_success_key"] == "is_success"


@pytest.mark.parametrize("step,expected", [(7, "PASS"), (8, "FAIL"), (9, "FAIL"), (10, "FAIL")])
def test_completion_is_checked_independently_at_the_real_end(step, expected):
    result = score(recorded(signals={step: False}))
    assert result.verdict == expected
    assert result.completion_failed_step == (step if expected == "FAIL" else None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"end": None},
        {"end": replace(END, success=False)},
        {"end": replace(END, success=None)},
        {"end": replace(END, truncated=True)},
        {"end": replace(END, terminated=False, truncated=True)},
        {"end": replace(END, step=20)},
        {"task": replace(TASK, hold_steps=11)},
        {"last": 9},
        {"last": 11},
        {"last": 30},
        {"missing": 2},
        {"missing": 9},
        {"signals": {4: None}},
        {"signals": {10: None}},
    ],
)
def test_short_or_conflicting_evidence_cannot_pass(kwargs):
    trace = recorded(**kwargs)
    assert score(trace).verdict == UNKNOWN
    violation = score(recorded(bump=3, **kwargs))
    assert violation.verdict == "FAIL" and violation.first_observed.step == 3
    assert violation.issues


def test_fixed_recordings_keep_the_original_format_and_clock(tmp_path):
    fixed = replace(TASK, early_success_key=None)
    save(recorded(task=fixed, end=None), tmp_path / "fixed")
    m = json.loads((tmp_path / "fixed" / "manifest.json").read_text())
    assert m["schema"] == "faultline.trace/2" and "end" not in m
    assert "early_success_key" not in m["scenario"]
    assert score(load(tmp_path / "fixed")).verdict == UNKNOWN
    assert score(recorded(task=fixed, last=30, end=None)).verdict == "PASS"
    with pytest.raises(ValueError, match="terminal task"):
        recorded(task=fixed)


def test_time_limit_at_the_full_budget_does_not_shorten_the_window():
    limit = EpisodeEnd(30, terminated=False, truncated=True, success=None)
    assert score(recorded(last=30, end=limit)).verdict == "PASS"
    assert score(recorded(last=30, end=limit, signals={28: False})).verdict == "FAIL"
    assert score(recorded(last=30, end=None)).verdict == "PASS"


def test_control_rate_diagnostic_never_fills_missing_samples():
    trace = recorded(last=30, end=None)
    result = score(replace(trace, samples=trace.samples.take(pa.array([0, 10, 20, 30]))))
    assert result.verdict == UNKNOWN
    assert "one sample per 10 physics steps" in " ".join(result.issues)
    baseline = score(replace(trace, samples=trace.samples.slice(0, 1)))
    assert baseline.verdict == UNKNOWN
    assert "only the baseline" in " ".join(baseline.issues)


@pytest.mark.parametrize("key", ["", " ", False, 1, "unchecked\n"])
def test_ambiguous_success_key_is_rejected(key):
    with pytest.raises(ValueError, match="identifier"):
        replace(TASK, early_success_key=key)


@pytest.mark.parametrize(
    "bad",
    [
        {"step": True},
        {"step": 0},
        {"step": 9},
        {"step": 40},
        {"terminated": 1},
        {"terminated": False},
        {"truncated": "no"},
        {"success": 1},
        {"unexpected": True},
    ],
)
def test_untrusted_terminal_fields_cannot_authorize_a_pass(tmp_path, bad):
    path = tmp_path / "episode"
    save(recorded(), path)
    meta = path / "manifest.json"
    payload = json.loads(meta.read_text())
    payload["end"].update(bad)
    meta.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load(path)


def test_no_silent_downgrade_or_implicit_early_success(tmp_path):
    path = tmp_path / "episode"
    save(recorded(), path)
    meta = path / "manifest.json"
    original = json.loads(meta.read_text())
    for field in ("end", "scenario"):
        meta.write_text(json.dumps({k: v for k, v in original.items() if k != field}))
        with pytest.raises(ValueError):
            load(path)
    meta.write_text(json.dumps({**original, "schema": "faultline.trace/2"}))
    with pytest.raises(ValueError):
        load(path)
    with pytest.raises(ValueError, match="control boundary"):
        replace(TASK, steps=32)


@pytest.mark.parametrize("other", [None, "other", "is_success"])
def test_compare_uses_the_contract_not_the_observed_length(tmp_path, other):
    start, stop = tmp_path / "full", tmp_path / "short"
    START.save(recorded(task=replace(TASK, early_success_key=other), last=30, end=None), start)
    START.save(recorded(bump=3), stop)
    result = compare(start, stop)
    if other == TASK.early_success_key:
        assert result["verdict"] == "FAIL" and result["counts"]["regressed"] == 1
        candidate = result["cases"][0]["candidate"]
        assert candidate["samples"] == 11 and candidate["planned_samples"] == 31
        assert candidate["end"]["step"] == 10
        assert compare(stop, start)["verdict"] == "PASS"
    else:
        assert result["verdict"] == UNKNOWN and result["paired"] == 0


def test_unknown_end_cannot_prove_a_fix_even_with_motion_failure(tmp_path):
    START.save(recorded(bump=3, end=None), tmp_path / "partial")
    START.save(recorded(), tmp_path / "clean")
    for gate in ("regressions", "all"):
        result = compare(tmp_path / "partial", tmp_path / "clean", gate=gate)
        assert result["verdict"] == UNKNOWN and result["counts"]["improved"] == 0
