"""Exercise the automatic MuJoCo readers independently of the optional environments."""

import json
import math
from copy import copy
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from faultline_robotics import (
    MujocoRecorder,
    Rule,
    Task,
    compare,
    evaluate_mujoco,
    joint_position_limit,
    load,
    max_contact_force,
    max_joint_speed,
    score,
)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: max_contact_force("", newtons=1),
        lambda: max_contact_force("arm", "arm", newtons=1),
        lambda: max_contact_force("arm", newtons=2, aggregation="mean"),
        lambda: max_contact_force("arm", newtons=-1),
        lambda: max_contact_force("arm", newtons=True),
        lambda: max_contact_force("arm", newtons=np.nan),
        lambda: max_joint_speed("elbow"),
        lambda: max_joint_speed("elbow", rad_s=1, m_s=1),
        lambda: max_joint_speed("elbow", rad_s=float("inf")),
        lambda: max_joint_speed("elbow", m_s=-1),
        lambda: joint_position_limit("elbow"),
        lambda: joint_position_limit("elbow", radians=(1, 0)),
        lambda: joint_position_limit("elbow", radians=(0, 1), meters=(0, 1)),
        lambda: joint_position_limit("elbow", meters=(0,)),
        lambda: joint_position_limit("elbow", meters=(0, float("inf"))),
        lambda: joint_position_limit("elbow", radians=(0, False)),
        lambda: joint_position_limit("elbow", radians=(0, 2**54 + 1)),
    ],
)
def test_invalid_units_and_limits_are_rejected_before_recording(factory):
    with pytest.raises(ValueError):
        factory()


def test_force_definition_is_symmetric_and_identifies_aggregation():
    pair = max_contact_force("hand", "block", newtons=10)
    assert pair == max_contact_force("block", "hand", newtons=10, aggregation="sum")
    assert (
        pair.version
        != max_contact_force("hand", "block", newtons=10, aggregation="max").version
    )
    assert pair.version != max_contact_force("hand", newtons=10).version
    assert pair.unit == "N"
    assert isinstance(pair, Rule)
    assert joint_position_limit("wrist", radians=(-1, 1)).max_value == 0


# A four-point box contact, an unrelated heavy impact, and two one-axis
# joints placed after free joints (qvel and qpos use different offsets).
XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .01"/>
    <body name="hand" pos="0 0 .049">
      <freejoint name="hand_free"/>
      <body name="finger">
        <geom name="pad" type="box" size=".05 .05 .05" mass="4"/>
      </body>
    </body>
    <body name="unrelated" pos="1 0 .045">
      <freejoint/>
      <geom type="sphere" size=".05" mass="50"/>
    </body>
    <body name="arm" pos="2 0 1">
      <joint name="elbow" type="hinge" axis="0 0 1"/>
      <geom type="sphere" size=".02" mass="1"/>
      <body name="slider" pos=".25 0 0">
        <joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="sphere" size=".02" mass="1"/>
      </body>
    </body>
    <body name="empty" pos="3 0 1"/>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def scene():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(XML)
    return mj, model, mj.MjData(model)


def recorder(scene, rules, *, steps=3, readings=None):
    _, model, data = scene
    return MujocoRecorder(
        model,
        data,
        Task(steps=steps, completion_id="test", rules=rules),
        policy_id="test",
        seed=5,
        settled=True,
        completed=lambda _: True,
        readings=readings,
    )


def pad_forces(mj, model, data):
    sample = copy(data)
    mj.mj_forward(model, sample)
    forces = []
    for index in range(sample.ncon):
        if model.geom("pad").id in sample.contact[index].geom:
            wrench = np.zeros(6)
            mj.mj_contactForce(model, sample, index, wrench)
            forces.append(float(wrench[0]))
    return forces


def test_pair_sums_matching_points_only_per_step_and_max_uses_one(scene, tmp_path):
    mj, model, data = scene
    initial = pad_forces(mj, model, data)
    assert len(initial) == 4 and sum(initial) > max(initial) > 0
    limit = (sum(initial) + max(initial)) / 2
    pair = max_contact_force("hand", "world", newtons=limit)
    largest = max_contact_force("hand", "world", newtons=limit, aggregation="max")
    all_others = max_contact_force("hand", newtons=limit)
    apart = max_contact_force("hand", "unrelated", newtons=0)
    no_touch = Rule("Separated", "1")
    capture = recorder(
        scene,
        [pair, largest, all_others, apart, no_touch],
        readings={no_touch.name: lambda _: True},
    )
    expected = []
    for step in range(3):
        if step:
            mj.mj_step(model, data)
        expected.append(pad_forces(mj, model, data))
        assert capture.capture(step)
    out = tmp_path / "contacts"
    result = capture.save(out)
    trace = load(out)
    assert json.loads((out / "manifest.json").read_text())["schema"] == "faultline.trace/5"
    assert score(trace) == result
    checks = {x.name: x for x in result.checks}
    assert checks[pair.name].first_observed.step == 0
    assert checks[largest.name].outcome == "PASS"
    for rule in (pair, all_others):
        assert trace.samples[rule.column].to_pylist() == [math.fsum(row) for row in expected]
    assert trace.samples[largest.column].to_pylist() == [max(row) for row in expected]
    assert trace.samples[apart.column].to_pylist() == [0, 0, 0]
    assert checks[apart.name].outcome == checks[no_touch.name].outcome == "PASS"


def test_changing_aggregation_or_bounds_cannot_be_scored_as_an_improvement(scene, tmp_path):
    mj, model, _ = scene
    for name, mode, low in (
        ("baseline", "sum", -1),
        ("maximum", "max", -1),
        ("range", "sum", -2),
    ):
        data = mj.MjData(model)
        capture = recorder(
            (mj, model, data),
            [
                max_contact_force("hand", "world", newtons=1e4, aggregation=mode),
                joint_position_limit("elbow", radians=(low, 1)),
            ],
        )
        for step in range(3):
            if step:
                mj.mj_step(model, data)
            assert capture.capture(step)
        assert capture.save(tmp_path / name).verdict == "PASS"
    for other in ("maximum", "range"):
        result = compare(tmp_path / "baseline", tmp_path / other)
        assert result["verdict"] == "INSUFFICIENT_DATA"
        assert "scoring rules differ" in str(result["cases"][0])


def test_hinge_and_slide_measure_inclusive_limits_and_both_directions(scene, tmp_path):
    mj, model, data = scene
    hinge = max_joint_speed("elbow", rad_s=2)
    slide = max_joint_speed("slide", m_s=1)
    angle = joint_position_limit("elbow", radians=(-1, 2))
    length = joint_position_limit("slide", meters=(0, 0.5))
    capture = recorder(scene, [hinge, angle, slide, length], steps=4)
    # Explicit states exercise exact equality, both signs and excursions on each side.
    for step, (pos, vel, offset, speed) in enumerate(
        [(-1, -2, 0.5, 1), (2, 2, 0, -1), (-1.5, -3, 0.75, 2), (2.25, 4, -0.5, -3)]
    ):
        if step:
            mj.mj_step(model, data)
        data.joint("elbow").qpos[:] = pos
        data.joint("elbow").qvel[:] = vel
        data.joint("slide").qpos[:] = offset
        data.joint("slide").qvel[:] = speed
        assert capture.capture(step)
    result = capture.save(tmp_path / "joints")
    values = load(tmp_path / "joints").samples
    assert values[hinge.column].to_pylist() == [2, 2, 3, 4]
    assert values[slide.column].to_pylist() == [1, 1, 2, 3]
    assert values[angle.column].to_pylist() == [0, 0, 0.5, 0.25]
    assert values[length.column].to_pylist() == [0, 0, 0.25, 0.5]
    assert all(
        check.first_observed.step == 2 and check.failed_samples == 2 for check in result.checks
    )
    assert result.completion == "PASS" and result.verdict == "FAIL"


def test_owned_loop_needs_no_measurement_callbacks(scene, tmp_path):
    _, model, data = scene
    data.joint("elbow").qvel[:] = -3
    task = Task(
        steps=4,
        control_interval=1,
        completion_id="ok",
        rules=(max_joint_speed("elbow", rad_s=2),),
    )
    report = evaluate_mujoco(
        model,
        data,
        task,
        policy=lambda _: None,
        observe=lambda _: None,
        apply_action=lambda data, action: None,
        completed=lambda _: True,
        output=tmp_path / "owned",
        policy_id="test",
        seed=7,
        settled=True,
    )
    assert report.first_observed.step == 0 and report.first_observed.value == 3


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        (max_joint_speed("missing", rad_s=1), "Unknown MuJoCo joint"),
        (max_joint_speed("elbow", m_s=1), "hinge"),
        (joint_position_limit("slide", radians=(0, 1)), "slide"),
        (max_joint_speed("hand_free", m_s=1), "free"),
        (max_contact_force("hand", "unknown", newtons=10), "Unknown MuJoCo contact"),
        (max_contact_force("empty", newtons=1), "no geoms"),
        (max_contact_force("hand", "finger", newtons=10), "overlap"),
        (replace(max_joint_speed("elbow", rad_s=1), unit="rpm"), "Invalid built-in"),
        (replace(max_contact_force("hand", newtons=1), name="other"), "Invalid built-in"),
        (
            replace(joint_position_limit("slide", meters=(0, 1)), max_value=1),
            "Invalid built-in",
        ),
    ],
)
def test_bad_model_or_recipe_fails_before_capture(scene, rule, reason):
    with pytest.raises(ValueError, match=reason):
        recorder(scene, [rule])


def test_custom_callback_cannot_override_a_measurement(scene):
    force = max_contact_force("hand", newtons=1)
    with pytest.raises(ValueError, match="readings callback"):
        recorder(scene, [force], readings={force.name: lambda _: 0})


@pytest.mark.parametrize(
    "rule",
    [
        max_contact_force("hand", newtons=1e5),
        max_joint_speed("elbow", rad_s=2),
        joint_position_limit("slide", meters=(-1, 1)),
    ],
)
def test_missing_measurement_blocks_a_pass_but_preserves_a_known_violation(
    scene, tmp_path, rule
):
    mj, model, data = scene
    capture = recorder(scene, [rule])
    for step in range(3):
        if step:
            mj.mj_step(model, data)
        assert capture.capture(step)
    assert capture.save(tmp_path / "ok").verdict == "PASS"
    trace = load(tmp_path / "ok")
    rows = trace.samples
    index = rows.schema.get_field_index(rule.column)

    def with_gap(peak):
        column = pa.array([0.0, None, peak], type=pa.float64())
        return score(replace(trace, samples=rows.set_column(index, rule.column, column)))

    assert with_gap(0.0).verdict == "INSUFFICIENT_DATA"
    failed = with_gap(rule.max_value + 1)
    assert failed.verdict == "FAIL" and failed.first_observed.step == 2


@pytest.mark.parametrize("disabled", ["mjDSBL_CONTACT", "mjDSBL_CONSTRAINT"])
def test_disabled_contacts_cannot_look_like_zero_force(scene, disabled):
    mj, model, data = scene
    capture = recorder(scene, [max_contact_force("hand", newtons=1)])
    model.opt.disableflags |= int(getattr(mj.mjtDisableBit, disabled))
    with pytest.raises(RuntimeError, match="disabled"):
        capture.capture(0)
