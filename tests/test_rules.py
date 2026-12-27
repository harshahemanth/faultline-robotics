"""No controller, plugin loader or simulator is required to judge a rule trace."""

import json
import math
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from faultline_robotics import (
    Context,
    EpisodeEnd,
    MotionLimit,
    Rule,
    RuleViolation,
    Task,
    TaskRecorder,
    compare,
    load,
    save,
    score,
    stays_upright,
)
from faultline_robotics.cli import main
from faultline_robotics.evidence import inspect_episode
from faultline_robotics.reporting import junit, markdown, save_report

SAFE = Rule("clear", "v1")
SPEED = Rule("wrist speed", "v2", max_value=1.0, unit="rad/s")
TASK = Task(
    steps=11, control_interval=5, hold_steps=2, completion_id="placed-v1", rules=(SPEED, SAFE)
)
MISSING = "INSUFFICIENT_DATA"


def capture(task=TASK, *, events=None, end=None, skip=(), limit=None, motion=None):
    rec = TaskRecorder(task, settled=True, source="fixture")
    last = end.step if end else task.steps - 1
    for step in range(last + 1 if limit is None else limit + 1):
        if step in skip:
            continue
        readings = {
            rule.name: np.bool_(True) if rule.max_value is None else np.float64(0.25)
            for rule in task.rules
        }
        readings.update((events or {}).get(step, {}))
        poses = {
            body.body: ((0.04 if step == motion else 0, 0, 0), (1, 0, 0, 0))
            for body in task.protected
        }
        rec.capture(step, completed=step >= last - 1, poses=poses, readings=readings)
    return rec.finish(end=end)


def store(path, trace):
    Context("test", "1", "cpu", "cell", "start", 22, path.name).save(trace, path)
    return path


def test_only_rule_data_crosses_the_boundary(tmp_path):
    trace = capture()
    assert trace.scenario.rules == (SAFE, SPEED)
    assert trace.samples.column_names == [
        "step",
        "completed",
        "clear.reading",
        "wrist speed.reading",
    ]
    path = store(tmp_path / "baseline", trace)
    raw = json.loads((path / "manifest.json").read_text())
    assert raw["schema"] == "faultline.trace/5" and raw["end"] is None
    assert raw["scenario"]["stop_on_success"] is False
    assert raw["scenario"]["early_success_key"] is None
    assert raw["scenario"]["rules"] == [
        {"name": "clear", "version": "v1", "max_value": None, "unit": None},
        {"name": "wrist speed", "version": "v2", "max_value": 1, "unit": "rad/s"},
    ]
    # A producer may choose another storage order.
    pq.write_table(trace.samples.select([3, 1, 0, 2]), path / "states.parquet")
    loaded = load(path)
    assert loaded.scenario == TASK and loaded.samples.equals(trace.samples)
    assert score(loaded).verdict == "PASS"
    episode = inspect_episode(path)
    assert episode.window() == []
    assert episode.summary()["peak_mm"] is None
    assert "movement" not in episode.summary(samples=10)


@pytest.mark.parametrize("step", [0, 1, 4, 5, 9, 10])
def test_boolean_violation_includes_initial_pose_and_final_step(step):
    report = score(capture(events={step: {"clear": False}}))
    assert report.completion == "PASS" and report.constraint == "FAIL"
    assert report.first_observed == RuleViolation(
        "predicate", step, "clear", "v1", False, None, None
    )
    assert report.checks[0].failed_samples == 1
    assert report.checks[0].last is (step != TASK.steps - 1)
    assert report.checks[0].peak is None


def test_scalar_is_inclusive_with_exact_first_crossing_and_peak():
    tiny = math.nextafter(1.0, 2.0)
    report = score(
        capture(
            events={2: {"wrist speed": 1}, 3: {"wrist speed": tiny}, 7: {"wrist speed": 4.5}}
        )
    )
    assert report.first_observed == RuleViolation(
        "maximum", 3, "wrist speed", "v2", tiny, 1, "rad/s"
    )
    speed = report.checks[1]
    assert speed.failed_samples == 2
    assert (speed.peak, speed.peak_step, speed.last) == (4.5, 7, 0.25)


@pytest.mark.parametrize(
    "value", [2**53 + 1, np.int64(2**53 + 1), np.uint64(2**64 - 1), 10**400]
)
def test_numeric_limits_and_readings_never_round_a_violation_into_a_pass(value):
    rule = Rule("counter", "1", max_value=2**53, unit="ticks")
    assert rule.sample(2**53) == rule.max_value
    with pytest.raises(ValueError, match="float64"):
        rule.sample(value)
    with pytest.raises(ValueError, match="float64"):
        replace(rule, max_value=value)


def test_signed_limit_preserves_numpy_measurements_and_negative_peak(tmp_path):
    limit = Rule("downward velocity", "1", max_value=np.float32(-0.5), unit="m/s")
    task = replace(TASK, rules=(limit,))
    trace = capture(
        task, events={i: {limit.name: -0.25 if i == 5 else -0.5} for i in range(11)}
    )
    report = score(load(store(tmp_path / "signed", trace)))
    assert report.constraint == "FAIL" and report.first_observed.step == 5
    assert report.checks[0].peak == -0.25 and report.checks[0].failed_samples == 1


@pytest.mark.parametrize("reading", [None, math.inf, -math.inf, math.nan])
def test_missing_data_never_hides_an_observed_violation(reading):
    events = {1: {"clear": None, "wrist speed": reading}}
    report = score(capture(events=events))
    assert report.verdict == MISSING and report.completion == "PASS"
    assert {check.outcome for check in report.checks} == {MISSING}
    events[3] = {"wrist speed": 1.01, "clear": False}
    failed = score(capture(events=events))
    assert failed.verdict == "FAIL" and failed.first_observed.name == "clear"
    assert all(check.outcome == "FAIL" for check in failed.checks)
    assert len(failed.issues) == 2


def test_external_nonfinite_column_and_missing_readings(tmp_path):
    rec = TaskRecorder(TASK, settled=True, source="manual")
    for step in range(11):
        rec.capture(step, completed=True, readings={"clear": True} if step else None)
    assert score(rec.finish()).verdict == MISSING
    trace = capture()
    column = pa.array([0.25, math.nan, *([0.25] * 9)])
    bad = trace.samples.set_column(3, SPEED.column, column)
    save(replace(trace, samples=bad), tmp_path / "missing")
    assert score(load(tmp_path / "missing")).verdict == MISSING


@pytest.mark.parametrize(
    "values",
    [
        {"clear": "false"},
        {"clear": 1},
        {"clear": 0.0},
        {"wrist speed": True},
        {"wrist speed": np.bool_(False)},
        {"wrist speed": "0"},
        {"typo": True},
    ],
)
def test_never_coerce_untrusted_readings(values):
    with pytest.raises(ValueError):
        capture(events={3: values})


@pytest.mark.parametrize(
    "args",
    [
        ("", "v1"),
        ("x", ""),
        ("x", 1),
        ("x\ny", "v1"),
        ("x", "v1", None, "N"),
        ("x", "v1", True, "N"),
        ("x", "v1", 1, ""),
        ("x", "v1", 1, None),
        ("x", "v1", math.inf, "N"),
        ("x", "v1", math.nan, "N"),
    ],
)
def test_invalid_rule_definitions(args):
    with pytest.raises(ValueError):
        Rule(*args)


@pytest.mark.parametrize(
    "rules", [(), (SAFE, SAFE), (SAFE, Rule("clear", "v9")), ("hi",), None]
)
def test_task_requires_distinct_constraints(rules):
    with pytest.raises(ValueError):
        replace(TASK, rules=rules)


@pytest.mark.parametrize(
    "tamper", ["drop", "type", "callback", "downgrade", "empty", "missing", "terminal"]
)
def test_structural_corruption_cannot_enable_a_pass(tmp_path, tamper):
    path = store(tmp_path / "test", capture())
    file = path / "manifest.json"
    meta = json.loads(file.read_text())
    rules = meta["scenario"]["rules"]
    if tamper in ("drop", "type"):
        table = capture().samples
        broken = (
            table.drop(["clear.reading"])
            if tamper == "drop"
            else table.set_column(2, "clear.reading", pa.array([1] * 11))
        )
        pq.write_table(broken, path / "states.parquet")
    elif tamper == "callback":
        rules[0]["callback"] = "do_not_import"
    elif tamper == "downgrade":
        meta["schema"] = "faultline.trace/2"
    elif tamper == "empty":
        rules.clear()
    elif tamper == "missing":
        del meta["scenario"]["rules"]
    else:
        meta["end"] = {"step": 5, "terminated": True, "truncated": False, "success": True}
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load(path)
    assert compare(path, path)["verdict"] == MISSING


def test_maximum_uses_literal_comparison_in_terminal_and_escaped_reports(tmp_path, capsys):
    before = store(tmp_path / "one", capture())
    after = store(tmp_path / "two", capture(events={3: {"wrist speed": 1.01}}))
    out = tmp_path / "reports"
    assert main(["compare", str(before), str(after), "--out", str(out)]) == 1
    console = capsys.readouterr().out
    assert "1.01 rad/s > 1 rad/s" in console and "&gt;" not in console
    assert "1.01 rad/s &gt; 1 rad/s" in (out / "summary.md").read_text()
    assert "1.01 rad/s &gt; 1 rad/s" in (out / "junit.xml").read_text()


def test_new_failure_even_when_another_rule_was_already_broken(tmp_path):
    old = store(tmp_path / "a", capture(events={1: {"clear": False}}))
    after = store(
        tmp_path / "b", capture(events={1: {"clear": False}, 3: {"wrist speed": 1.01}})
    )
    report = compare(old, after, gate="regressions")
    assert report["verdict"] == "FAIL"
    row = report["cases"][0]
    assert row["candidate"]["first_observed"]["step"] == 1
    assert row["first_new_constraint"]["step"] == 3
    assert row["first_new_constraint"]["control"] == 0
    assert row["constraint_changes"] == [
        {"name": "wrist speed", "rule": "maximum", "version": "v2", "change": "regressed"}
    ]
    assert "1.01 rad/s &gt; 1 rad/s" in markdown(report)
    assert "wrist speed" in junit(report)
    assert compare(after, old)["verdict"] == "FAIL"
    assert compare(after, old, gate="regressions")["verdict"] == "PASS"


def test_mixed_changing_checks_and_upright_rescore(tmp_path):
    task = replace(TASK, protected=(MotionLimit("clear"),))
    before = store(tmp_path / "spin", capture(task, motion=2))
    after = store(tmp_path / "bump", capture(task, events={6: {"clear": False}}))
    result = compare(
        before, after, gate="regressions", upright=stays_upright("clear", max_tilt=0.2)
    )
    assert result["verdict"] == "FAIL"
    row = result["cases"][0]
    assert [x["change"] for x in row["constraint_changes"]] == ["improved", "regressed"]
    assert row["first_new_constraint"]["name"] == "clear"
    assert row["first_new_constraint"]["control"] == 1
    assert len(row["candidate"]["checks"]) == 4
    assert row["candidate"]["checks"][2]["curve"][6] == [6, False]
    tied = score(capture(task, events={3: {"clear": False}}, motion=3))
    assert tied.first_observed.rule == "displacement_m"


@pytest.mark.parametrize(
    "rule",
    [
        replace(SPEED, version="v3"),
        replace(SPEED, unit="deg/s"),
        replace(SPEED, max_value=2.0),
        replace(SPEED, name="x"),
        Rule("wrist speed", "v2"),
    ],
)
@pytest.mark.parametrize("gate", ["all", "regressions"])
def test_different_rule_contracts_cannot_pair(tmp_path, rule, gate):
    left = store(tmp_path / "old", capture())
    right = store(tmp_path / "new", capture(replace(TASK, rules=(SAFE, rule))))
    result = compare(left, right, gate=gate)
    assert result["verdict"] == MISSING and result["paired"] == 0
    assert "scoring rules" in result["cases"][0]["problem"]


def test_true_end_cutoff_and_gap(tmp_path):
    task = replace(TASK, early_success_key="ok")
    end = EpisodeEnd(5, True, False, True)
    early = store(tmp_path / "early", capture(task, end=end))
    full = store(tmp_path / "full", capture(task))
    assert compare(full, early)["verdict"] == "PASS"
    for i, trace in enumerate(
        (
            capture(task, limit=5),
            capture(task, end=replace(end, truncated=True)),
            capture(task, end=end, skip=(2,)),
            capture(task, end=end, events={4: {"clear": None}}),
        )
    ):
        incomplete = store(tmp_path / str(i), trace)
        assert compare(incomplete, full, gate="regressions")["verdict"] == MISSING
        assert compare(full, incomplete)["verdict"] == MISSING


def test_cli_and_untrusted_labels_are_inert(tmp_path, capsys):
    label = "gate</script><b>closed"
    task = replace(TASK, rules=(Rule(label, "v2"),))
    before = store(tmp_path / "one", capture(task))
    after = store(tmp_path / "two", capture(task, events={4: {label: False}}))
    assert main(["rescore", str(after)]) == 1
    assert f"{label} (version v2) returned false" in capsys.readouterr().out
    assert main(["compare", str(before), str(after), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    save_report(report, tmp_path / "out")
    html = (tmp_path / "out/index.html").read_text()
    assert label not in html and label not in markdown(report) and label not in junit(report)
    data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["report"] == report
