"""Primary task success, persistence and end state are different observations."""

import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from faultline_robotics import (
    Context,
    EpisodeEnd,
    FollowUpRecorder,
    MotionLimit,
    MujocoRecorder,
    Task,
    TaskRecorder,
    compare,
    inspect_follow_up,
    load,
    score,
)
from faultline_robotics.cli import main
from faultline_robotics.reporting import junit, markdown

TASK = Task(11, "placed", (MotionLimit("bottle"),), dt=0.01, control_interval=5, hold_steps=2)
BASE = Context("MuJoCo", "3.3.7", "cpu", "scene", "start", 11, "policy")
STILL = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


def primary(path, *, task=TASK, last=10, success=True, context=BASE, end=None):
    recorder = TaskRecorder(task, settled=True, source="fixture")
    for step in range(last + 1):
        recorder.capture(
            step,
            completed=success and step >= last - task.hold_steps + 1,
            poses={"bottle": STILL},
        )
    context.save(recorder.finish(end=end), path)


def observed(path, *, lose=(), procedure="zero-arm/hold-v1", seconds=1, stop=None, **kwargs):
    primary(path, **kwargs)
    recorder = FollowUpRecorder(path, procedure=procedure, seconds=seconds)
    for control, step in enumerate(recorder.steps, 1):
        if stop == control:
            break
        recorder.capture(step, completed=np.bool_(control not in lose))
    return recorder.save()


def test_a_transient_loss_is_distinct_from_the_final_observation(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    good = observed(a)
    bad = observed(b, lose=[3], context=replace(BASE, policy="new"))
    assert good.at_end and good.outcome == "PASS"
    assert bad == inspect_follow_up(b, seconds=1)
    assert bad.outcome == "FAIL" and bad.at_end and bad.observed == bad.expected == 20
    assert bad.first_loss_step == 25 and bad.first_loss_s == pytest.approx(0.15)
    assert score(load(b)).verdict == "PASS"
    assert compare(a, b)["verdict"] == "PASS"
    for gate in ("all", "regressions"):
        report = compare(a, b, gate=gate, follow_up_seconds=1)
        assert report["verdict"] == "FAIL"
        assert report["cases"][0]["regressions"] == ["follow_up"]
        assert report["cases"][0]["candidate"]["verdict"] == "PASS"
        assert report["counts"]["candidate_follow_up_failed"] == 1
        assert report["counts"]["candidate_lost_at_end"] == 0
        assert report["transitions"]["follow_up"]["lost"] == 1
        assert report["transitions"]["completion"]["lost"] == 0
        assert "recovered by the end" in markdown(report)
        assert ET.fromstring(junit(report)).find("testcase/failure") is not None


def test_lost_at_final_sample_and_fix(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    lost = observed(a, lose=[20])
    observed(b)
    assert lost.at_end is False and lost.first_loss_step == 110 and lost.first_loss_s == 1.0
    report = compare(a, b, follow_up_seconds=1)
    assert report["counts"]["baseline_lost_at_end"] == 1
    assert report["counts"]["candidate_follow_up_checked"] == 1
    assert report["verdict"] == "PASS" and report["cases"][0]["change"] == "improved"
    for gate, expected in (("all", "FAIL"), ("regressions", "PASS")):
        repeated = compare(a, a, gate=gate, follow_up_seconds=1)
        assert repeated["verdict"] == expected
        assert (ET.fromstring(junit(repeated)).find("testcase/failure") is not None) == (
            gate == "all"
        )


def test_follow_up_starts_from_observed_success_and_uses_the_same_predicate(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    task = replace(TASK, steps=51, stop_on_success=True)
    x = observed(a, task=task, last=5)
    y = observed(b, task=task, last=15, lose=[1])
    assert (x.start_step, y.start_step) == (5, 15)
    assert y.first_loss_step == 20 and y.first_loss_s == 0.05
    assert compare(a, b, follow_up_seconds=1)["verdict"] == "FAIL"


def test_failed_tasks_need_no_follow_up(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    primary(a, success=False)
    with pytest.raises(ValueError, match="successful"):
        FollowUpRecorder(a, procedure="hold")
    observed(b)
    for pair, verdict in (((a, b), "PASS"), ((b, a), "FAIL"), ((a, a), "FAIL")):
        result = compare(*pair, follow_up_seconds=1)
        assert result["paired"] == 1 and result["verdict"] == verdict
        assert result["transitions"]["follow_up"]["paired"] == 0
    assert compare(a, b, follow_up_seconds=1)["counts"]["baseline_follow_up_checked"] == 0


@pytest.mark.parametrize(
    "problem",
    [
        "short",
        "empty",
        "missing",
        "null",
        "gap",
        "duplicate",
        "foreign",
        "changed",
        "invalid",
        "bool-step",
        "number",
        "extra",
        "cached",
        "duplicate-field",
        "no-file",
        "symlink",
        "duration",
        "procedure",
    ],
)
def test_missing_inconsistent_or_untrusted_data_never_passes(tmp_path, problem):
    a, b = tmp_path / "a", tmp_path / "b"
    observed(a)
    side = b / "follow-up.json"
    if problem == "no-file":
        primary(b)
    elif problem == "short" or problem == "empty":
        assert observed(b, stop=20 if problem == "short" else 1).outcome == "INSUFFICIENT_DATA"
    elif problem == "procedure":
        observed(b, procedure="different")
    elif problem == "duration":
        observed(b, seconds=0.5)
    elif problem == "foreign":
        primary(b, context=replace(BASE, policy="new-policy"))
        shutil.copyfile(a / "follow-up.json", side)
    elif problem == "symlink":
        primary(b)
        side.symlink_to(a / "follow-up.json")
    else:
        observed(b)
        data = json.loads(side.read_text())
        samples = data["samples"]
        if problem == "missing":
            samples.pop()
        if problem == "null":
            samples[3][1] = None
        if problem == "number":
            samples[3][1] = 1
        if problem == "gap":
            samples[3][0] += 1
        if problem == "duplicate":
            samples[3][0] = samples[2][0]
        if problem == "bool-step":
            samples[0][0] = True
        if problem == "extra":
            samples.append([115, True])
        if problem == "changed":
            file = b / "manifest.json"
            file.write_text(file.read_text() + " ")
        if problem == "cached":
            data["outcome"] = "PASS"
        encoded = json.dumps(data)
        if problem == "invalid":
            encoded = "{"
        if problem == "duplicate-field":
            encoded = '{"seconds":1,' + encoded[1:]
        side.write_text(encoded)
    for gate in ("all", "regressions"):
        report = compare(a, b, follow_up_seconds=1, gate=gate)
        assert report["verdict"] == "INSUFFICIENT_DATA" and report["paired"] == 0
        assert report["counts"]["candidate_follow_up_checked"] == 0
        assert ET.fromstring(junit(report)).find("testcase/error") is not None
        assert str(tmp_path) not in json.dumps(report)


def test_cohort_cannot_mix_procedures(tmp_path):
    for i in range(2):
        for side in ("a", "b"):
            observed(
                tmp_path / side / str(i),
                context=replace(BASE, seed=i),
                procedure=f"control-{i}",
            )
    report = compare(tmp_path / "a", tmp_path / "b", follow_up_seconds=1, workers=2)
    assert report["paired"] == 1 and report["verdict"] == "INSUFFICIENT_DATA"
    assert "procedures" in report["cases"][1]["problem"]


@pytest.mark.parametrize(
    "seconds", [True, False, 0, -1, float("inf"), float("nan"), 0.051, 0.001, 1e6]
)
def test_duration_must_span_whole_control_intervals(tmp_path, seconds):
    primary(tmp_path / "trial")
    with pytest.raises(ValueError):
        FollowUpRecorder(tmp_path / "trial", procedure="hold", seconds=seconds)


@pytest.mark.parametrize("procedure", ["", None, "\\n\n", "x" * 129])
def test_procedure_required(tmp_path, procedure):
    primary(tmp_path / "trial")
    with pytest.raises(ValueError):
        FollowUpRecorder(tmp_path / "trial", procedure=procedure)


def test_no_continuation_after_terminal_event(tmp_path):
    path = tmp_path / "episode"
    task = replace(TASK, early_success_key="success")
    primary(path, task=task, last=5, end=EpisodeEnd(5, True, False, True))
    assert score(load(path)).verdict == "PASS"
    with pytest.raises(ValueError, match="terminated"):
        FollowUpRecorder(path, procedure="hold")
    assert compare(path, path, follow_up_seconds=1)["verdict"] == "INSUFFICIENT_DATA"


def test_unknown_completion_sample_is_missing_data(tmp_path):
    path = tmp_path / "episode"
    primary(path)
    rec = FollowUpRecorder(path, procedure="hold", seconds=0.1)
    with pytest.raises(ValueError, match="boundary"):
        rec.capture(1, completed=True)
    with pytest.raises(ValueError, match="boolean"):
        rec.capture(15, completed=1)
    rec.capture(15, completed=None)
    rec.capture(20, completed=True)
    assert rec.save().outcome == "INSUFFICIENT_DATA"
    assert inspect_follow_up(path).at_end is None
    with pytest.raises(FileExistsError):
        rec.save()
    with pytest.raises(FileExistsError):
        FollowUpRecorder(path, procedure="hold")


def test_no_edit_between_follow_up_and_save(tmp_path):
    path = tmp_path / "episode"
    primary(path)
    rec = FollowUpRecorder(path, procedure="hold")
    file = path / "context.json"
    file.write_text(file.read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        rec.save()


def test_cli_informational_inspection_and_explicit_gate(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    observed(a)
    observed(b, lose=[4])
    assert main(["inspect", str(b)]) == 0
    assert "Follow-up FAIL" in capsys.readouterr().out
    assert main(["rescore", str(b)]) == 0
    capsys.readouterr()
    assert main(["rescore", str(b), "--json", "--follow-up-seconds", "1"]) == 1
    info = json.loads(capsys.readouterr().out)
    assert info["follow_up"]["first_loss_step"] == 30
    assert info["primary_verdict"] == "PASS" and info["verdict"] == "FAIL"
    assert (
        main(
            [
                "compare",
                str(a),
                str(b),
                "--follow-up-seconds",
                "1",
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 1
    )
    assert "lost completion" in (tmp_path / "out" / "summary.md").read_text()


def live(path):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>'
        '<body name="bottle"><geom type="sphere" size=".01"/></body>'
        '<body name="puck"><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".01"/></body>'
        "</worldbody></mujoco>"
    )
    data = mj.MjData(model)
    task = replace(TASK, steps=51, stop_on_success=True)
    rec = MujocoRecorder(
        model,
        data,
        task,
        policy_id="slide",
        seed=1,
        settled=True,
        completed=lambda d: 0.03 <= d.body("puck").xpos[0] <= 0.11,
    )
    assert rec.capture(0)
    data.qvel[0] = 1
    for tick in range(1, task.steps):
        mj.mj_step(model, data)
        assert rec.capture(tick)
        if rec.success_step is not None:
            break
    assert rec.success_step == 5 and rec.save(path).verdict == "PASS"
    return rec, data, lambda n=5: mj.mj_step(model, data, nstep=n)


def test_native_mujoco_reuses_callback_and_checks_clock(tmp_path):
    rec, data, advance = live(tmp_path / "episode")
    result = rec.follow_up(advance, procedure="coast-v1", seconds=0.2)
    assert result.at_end is False and result.first_loss_step == 15
    assert data.time == pytest.approx(0.25)
    assert inspect_follow_up(tmp_path / "episode") == result


def test_native_wrong_advance_blocks_gate_and_never_resets(tmp_path):
    rec, data, advance = live(tmp_path / "episode")
    result = rec.follow_up(lambda: advance(6), procedure="coast-v1", seconds=0.2)
    assert result.outcome == "INSUFFICIENT_DATA" and result.observed == 0
    assert data.time == pytest.approx(0.11)


def test_native_mujoco_must_continue_the_saved_episode(tmp_path):
    rec, data, advance = live(tmp_path / "episode")
    data.qpos[0] += 0.01
    with pytest.raises(ValueError, match="changed"):
        rec.follow_up(advance, procedure="coast-v1")
    assert data.time == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("filename", "field"), [("context.json", "policy"), ("manifest.json", "source")]
)
def test_native_follow_up_rejects_a_relabelled_episode_before_advancing(
    tmp_path, filename, field
):
    episode = tmp_path / "episode"
    rec, data, advance = live(episode)
    path = episode / filename
    metadata = json.loads(path.read_text())
    metadata[field] = "different-run"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="changed"):
        rec.follow_up(advance, procedure="coast-v1")
    assert data.time == pytest.approx(0.05)
    assert not (episode / "follow-up.json").exists()


def test_copyable_follow_up_example(tmp_path, monkeypatch, capsys):
    import runpy

    pytest.importorskip("mujoco")
    monkeypatch.chdir(tmp_path)
    assert main(["init", "--example", "follow-up"]) == 0
    module = runpy.run_path("mujoco_follow_up.py")
    assert module["run"](tmp_path / "run") == 1
    assert "step 175 (+0.1 s)" in capsys.readouterr().out
    baseline = tmp_path / "run/baseline"
    candidate = tmp_path / "run/candidate"
    assert compare(baseline, candidate)["verdict"] == "PASS"
    assert inspect_follow_up(candidate).timeline == "1" + "0" * 19
    assert compare(candidate, baseline, follow_up_seconds=1)["verdict"] == "PASS"
    assert (tmp_path / "run/report/index.html").exists()
