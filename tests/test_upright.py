"""World tilt is absolute, even when the first pose is already tilted."""

import math
from dataclasses import replace

import pytest

from faultline_robotics import (
    Context,
    MotionLimit,
    Recorder,
    Scenario,
    Task,
    TaskRecorder,
    compare,
    score,
    stays_upright,
)
from faultline_robotics.cli import main
from faultline_robotics.reporting import junit, markdown

TASK = Task(
    steps=7,
    control_interval=2,
    protected=(MotionLimit("bottle"), MotionLimit("cup")),
    completion_id="placed",
)
START = Context("fixture", "1", "cpu", "table", "start", 7, "baseline")
UPRIGHT = stays_upright("bottle", max_tilt=0.2)
IDENTITY = (1, 0, 0, 0)
UNKNOWN = "INSUFFICIENT_DATA"


def orientation(pitch=0.0, *, yaw=0.0):
    """Apply pitch around Y, then yaw around world Z, in wxyz order."""
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return cy * cp, -sy * sp, cy * sp, sy * cp


def episode(rotations=None, *, moves=(), cup=None, steps=None, task=TASK):
    recorder = TaskRecorder(task, settled=True, source="fixture")
    for step in range(task.steps) if steps is None else steps:
        poses = {
            "bottle": (
                (0.02 if step in moves else 0, 0, 0),
                (rotations or {}).get(step, IDENTITY),
            ),
            "cup": ((0, 0, 0), (cup or {}).get(step, IDENTITY)),
        }
        recorder.capture(
            step,
            completed=step == task.steps - 1,
            poses={limit.body: poses[limit.body] for limit in task.protected},
        )
    return recorder.finish()


def paired(tmp_path, before, after, *, rule=UPRIGHT, gate="regressions"):
    START.save(before, tmp_path / "before")
    replace(START, policy="candidate").save(after, tmp_path / "after")
    return compare(tmp_path / "before", tmp_path / "after", upright=rule, gate=gate)


def test_yaw_is_ignored_only_for_selected_bodies_and_rescoring_is_reversible():
    spin = {2: orientation(yaw=math.pi)}
    trace = episode(spin, cup=spin)
    original = score(trace)
    assert original.first_body == "bottle" and original.first_observed.rule == "rotation_rad"
    selected = score(trace, upright=UPRIGHT)
    assert {(c.body, c.rule): c.outcome for c in selected.checks} == {
        ("bottle", "displacement_m"): "PASS",
        ("bottle", "tilt_rad"): "PASS",
        ("cup", "displacement_m"): "PASS",
        ("cup", "rotation_rad"): "FAIL",
    }
    both = [UPRIGHT, stays_upright("cup", max_tilt=0.1)]
    assert score(trace, upright=both).verdict == "PASS"
    assert score(trace) == original


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("angle", [0.35, math.pi])
def test_combined_yaw_and_pitch_including_inversion(sign, angle):
    quaternion = tuple(sign * part for part in orientation(angle, yaw=1.7))
    result = score(episode({3: quaternion}), upright=UPRIGHT)
    assert result.completion == "PASS" and result.constraint == "FAIL"
    event = result.first_observed
    assert (event.rule, event.step, event.limit) == ("tilt_rad", 3, 0.2)
    assert event.value == pytest.approx(angle)


@pytest.mark.parametrize(
    "limit, angle, expected",
    [
        (0.2, 0.2, "PASS"),
        (0.2, 0.2 + 1e-9, "FAIL"),
        (1e-9, 2e-9, "FAIL"),
    ],
)
def test_tilt_limit_is_inclusive_without_blinding_small_angles(limit, angle, expected):
    rule = stays_upright("bottle", max_tilt=limit)
    assert score(episode({2: orientation(angle)}), upright=rule).verdict == expected


@pytest.mark.parametrize(
    "limit,angle,reading",
    [(0.2, 0.200000001, "0.200000001"), (1e-9, 2e-9, "2e-09")],
)
def test_report_preserves_the_actual_crossing(tmp_path, capsys, limit, angle, reading):
    rule = stays_upright("bottle", max_tilt=limit)
    result = paired(tmp_path, episode(), episode({2: orientation(angle)}), rule=rule)
    row = result["cases"][0]
    tilt = row["candidate"]["checks"][1]
    actual = row["first_new_motion"]["value"]
    assert dict(tilt["curve"])[2] == actual > limit
    assert f"tilt {reading} rad &gt; {limit:g} rad" in markdown(result)
    assert f"tilt {reading} rad &gt; {limit:g} rad" in junit(result)
    assert main(["rescore", str(tmp_path / "after"), "--upright", "bottle", str(limit)]) == 1
    assert f"{reading} > {limit:g}" in capsys.readouterr().out


def test_passing_summary_discloses_changed_criterion(tmp_path):
    yaw = episode({1: orientation(yaw=1)})
    result = paired(tmp_path, episode(), yaw)
    assert result["verdict"] == "PASS"
    for output in (markdown(result), junit(result)):
        assert "Tilt replaces rotation for bottle (0.2 rad)" in output


@pytest.mark.parametrize(
    "axis, pitch",
    [((2, 0, 0), -math.pi / 2), ((-2, 0, 0), math.pi / 2), ((0, 0, -3), math.pi)],
)
def test_local_up_is_a_signed_direction(axis, pitch):
    poses = {step: orientation(pitch, yaw=step) for step in range(TASK.steps)}
    trace = episode(poses)
    rule = stays_upright("bottle", max_tilt=0.2, local_up=axis)
    assert score(trace, upright=rule).verdict == "PASS"
    assert score(trace, upright=UPRIGHT).first_observed.step == 0


@pytest.mark.parametrize(
    "axis, level, limit",
    [((0, 0, -1), -math.pi, 0.2), ((1, 0, 0), -math.pi / 2, 0.01)],
)
def test_inclusive_tilt_limit_with_nonstandard_axes(axis, level, limit):
    # A large initial rotation can introduce roundoff even at a small tilt.
    rule = stays_upright("bottle", max_tilt=limit, local_up=axis)
    poses = {step: orientation(level + limit, yaw=step) for step in range(TASK.steps)}
    assert score(episode(poses), upright=rule).verdict == "PASS"
    poses[4] = orientation(level + limit + 1e-9)
    assert score(episode(poses), upright=rule).first_observed.step == 4


def test_initial_tilt_is_a_violation_before_the_first_control(tmp_path):
    trace = episode({step: orientation(0.4) for step in range(TASK.steps)})
    assert score(trace).verdict == "PASS"
    result = paired(tmp_path, trace, trace, gate="all")
    assert result["verdict"] == "FAIL"
    event = result["cases"][0]["candidate"]["first_observed"]
    assert (event["rule"], event["step"], event["seconds"], event["control"]) == (
        "tilt_rad",
        0,
        0.0,
        None,
    )


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({0: None}, id="no initial quaternion"),
        pytest.param({2: None}, id="missing"),
        pytest.param({2: (0, 0, 0, 0)}, id="zero"),
        pytest.param({2: (3, 0, 0, 0)}, id="not unit"),
        pytest.param({2: (1, 0, math.nan, 0)}, id="nan"),
    ],
)
def test_unknown_orientation_blocks_a_pass_but_preserves_later_known_tilt(bad):
    trace = episode(bad)
    assert score(trace, upright=UPRIGHT).verdict == UNKNOWN
    result = score(episode({**bad, 4: orientation(0.3)}), upright=UPRIGHT)
    assert result.issues and result.verdict == "FAIL"
    assert result.first_observed.step == 4


def test_gap_preserves_physics_step_but_cannot_establish_a_fix(tmp_path):
    steps = [0, 1, 3, 4, 5, 6]
    assert score(episode(steps=steps), upright=UPRIGHT).verdict == UNKNOWN
    partial = episode({4: orientation(0.45)}, steps=steps)
    result = score(partial, upright=UPRIGHT)
    assert result.verdict == "FAIL" and result.first_observed.step == 4
    comparison = paired(tmp_path, partial, episode())
    assert comparison["verdict"] == UNKNOWN and comparison["counts"]["improved"] == 0


def test_new_tilt_is_detected_despite_earlier_displacement_and_yaw(tmp_path):
    # Rotate a nonstandard up vector onto world +Z, then spin the upright bottle.
    level = -math.atan2(3, 4)
    start = {step: orientation(level, yaw=step) for step in range(TASK.steps)}
    tipped = {**start, 3: orientation(level + 0.3, yaw=3), 5: orientation(level + 0.6)}
    rule = stays_upright("bottle", max_tilt=0.2, local_up=(3, 0, 4))
    result = paired(
        tmp_path, episode(start, moves=[1]), episode(tipped, moves=[1]), rule=[rule]
    )
    assert result["verdict"] == "FAIL"
    row = result["cases"][0]
    assert row["baseline"]["first_observed"] == row["candidate"]["first_observed"]
    assert row["candidate"]["first_observed"]["rule"] == "displacement_m"
    assert row["motion_changes"] == [
        {"body": "bottle", "rule": "tilt_rad", "change": "regressed"}
    ]
    tilt = next(check for check in row["candidate"]["checks"] if check["rule"] == "tilt_rad")
    assert tilt["local_up"] == pytest.approx((0.6, 0, 0.8))
    expected = dict.fromkeys(start, 0.0)
    expected.update({3: 0.3, 5: 0.6})
    assert dict(tilt["curve"]) == pytest.approx(expected)
    assert tilt["peak_step"] == 5 and tilt["peak"] == pytest.approx(0.6)
    event = row["first_new_motion"]
    assert event == tilt["first_observed"]
    assert (event["body"], event["rule"], event["step"]) == ("bottle", "tilt_rad", 3)
    assert event["control"] == 1 and event["seconds"] == 0.006
    assert event["value"] == pytest.approx(0.3)


def test_scene_identity_tracks_the_effective_direction_and_limit_independent_of_order(tmp_path):
    before, after = tmp_path / "before", tmp_path / "after"
    START.save(episode(), before)
    replace(START, policy="candidate").save(episode(), after)

    def scene(*rules):
        result = compare(before, after, upright=list(rules))
        return result["cases"][0]["identity"]["scene"]

    cup = stays_upright("cup", max_tilt=0.1)
    original = scene(UPRIGHT, cup)
    assert scene(cup, UPRIGHT) == original
    assert scene(cup, stays_upright("bottle", max_tilt=0.2, local_up=(0, 0, 2))) == original
    assert scene(cup, stays_upright("bottle", max_tilt=0.2, local_up=(0, 0, -1))) != original
    assert scene(cup, stays_upright("bottle", max_tilt=0.3)) != original
    assert scene() != original


@pytest.mark.parametrize("limit", [True, 0, -1, math.inf, math.nan, math.pi + 0.01])
def test_invalid_tilt_limit(limit):
    with pytest.raises(ValueError):
        stays_upright("bottle", max_tilt=limit)


@pytest.mark.parametrize(
    "axis", [(0, 0, 0), (0, 1), (0, 1, 0, 1), (0, math.inf, 1), (math.nan, 0, 1)]
)
def test_invalid_local_up(axis):
    with pytest.raises(ValueError):
        stays_upright("bottle", max_tilt=0.2, local_up=axis)


def test_duplicate_rule_is_ambiguous():
    with pytest.raises(ValueError):
        score(episode(), upright=[UPRIGHT, stays_upright("bottle", max_tilt=0.5)])


def test_legacy_trace_cannot_silently_ignore_the_rule():
    scenario = Scenario(steps=2, hold_steps=1, goal=(0, 0, 0), neighbor="bottle")
    recorder = Recorder(scenario, settled=True, source="fixture")
    for step in range(scenario.steps):
        recorder.capture(
            step,
            released=True,
            target_xyz=scenario.goal,
            neighbor_xyz=(0, 0, 0),
            neighbor_wxyz=IDENTITY,
        )
    with pytest.raises(ValueError):
        score(recorder.finish(), upright=UPRIGHT)


def test_unrecorded_body_raises_on_score_and_blocks_comparison(tmp_path):
    missing = episode(task=replace(TASK, protected=(MotionLimit("cup"),)))
    with pytest.raises(ValueError):
        score(missing, upright=UPRIGHT)
    result = paired(tmp_path, missing, missing)
    assert result["verdict"] == UNKNOWN and result["paired"] == 0
    assert result["counts"]["inconclusive"] == 1
