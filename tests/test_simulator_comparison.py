"""An explicit cross-build comparison must still match the experiment."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from faultline_robotics import Context, SimulationInputs, compare, save
from faultline_robotics.cli import main
from faultline_robotics.demo import example
from faultline_robotics.reporting import markdown

ROOT = Path(__file__).resolve().parents[1] / "examples/libero"
BEFORE = ROOT / "3.17.0" / "A"
AFTER = ROOT / "3.3.7" / "A"
BASE = Context("MuJoCo", "3.3.7", "cpu", "scene", "state", 9, "checkpoint-a")
INPUTS = SimulationInputs.from_bytes(
    scene=b"xml+assets", start=b"qpos+qvel", configuration=b"controller-v1"
)
NEXT = replace(BASE, version="3.3.0")


def test_cross_build_example_requires_explicit_opt_in():
    default = compare(BEFORE, AFTER)
    assert default["paired"] == 0 and default["verdict"] == "INSUFFICIENT_DATA"
    assert "--mode simulator" in markdown(default)
    report = compare(BEFORE, AFTER, mode="simulator", min_pairs=2, gate="regressions")
    assert report == compare(
        BEFORE, AFTER, mode="simulator", min_pairs=2, gate="regressions", workers=2
    )
    assert report["verdict"] == "FAIL" and report["paired"] == 2
    assert report["transitions"]["constraint"]["lost"] == 1
    assert report["transitions"]["completion"]["both_passed"] == 2
    assert report["cases"][1]["first_new_motion"]["step"] == 3236
    for row in report["cases"]:
        assert row["matched_on"] == "assigned"
        assert row["changes"]["recorded_start_changed"]
        assert not row["changes"]["policy_changed"]
        assert row["changes"]["version_changed"]
        assert row["changes"]["simulator_changed"] and not row["changes"]["engine_changed"]
        assert not row["changes"]["start_changed"]
        assert row["candidate_identity"]["engine"] == "MuJoCo 3.3.7"
    assert "MuJoCo 3.17.0 → MuJoCo 3.3.7" in markdown(report)


def test_cli_simulator_mode(tmp_path, capsys):
    output = tmp_path / "review"
    args = [
        "compare",
        str(BEFORE),
        str(AFTER),
        "--out",
        str(output),
        "--mode",
        "simulator",
        "--json",
    ]
    assert main(args) == 1
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads((output / "comparison.json").read_text())
    assert data["mode"] == "simulator"
    assert "Same assigned reset" in (output / "summary.md").read_text()


@pytest.mark.parametrize(
    "field,value",
    [
        ("weights_sha256", "f" * 64),
        ("seed", 1),
        ("reset_index", 4),
        ("initial_state_sha256", "e" * 64),
        ("bddl_sha256", "d" * 64),
        ("action_mode", "changed"),
        ("execute", 8),
        ("policy", "new-model"),
        ("platform", "other"),
        ("torch", "changed"),
        ("robosuite", "changed"),
        ("mujoco", "3.17.0"),
        ("unrecognized_setting", "check-me"),
    ],
)
def test_libero_only_the_engine_version_may_change(tmp_path, field, value):
    path = tmp_path / "copy"
    shutil.copytree(AFTER / "reset-03", path)
    manifest = path / "libero.json"
    value_before = json.loads(manifest.read_text())
    value_before["run"][field] = value
    manifest.write_text(json.dumps(value_before))
    result = compare(BEFORE / "reset-03", path, mode="simulator", gate="regressions")
    assert result["paired"] == 0 and result["verdict"] == "INSUFFICIENT_DATA"


def test_both_directions_remain_visible_with_equal_success_counts(tmp_path):
    a, b = tmp_path / "before", tmp_path / "after"
    for idx, (left, right) in enumerate(
        [("clean", "miss"), ("miss", "clean"), ("clean", "clean"), ("miss", "miss")]
    ):
        replace(BASE, seed=idx).save(example(left), a / str(idx))
        replace(NEXT, seed=idx).save(example(right), b / str(idx))
    result = compare(a, b, mode="simulator", gate="regressions")
    stats = result["transitions"]["completion"]
    assert stats == dict(paired=4, lost=1, gained=1, changed=2, both_passed=1, both_failed=1)
    assert result["verdict"] == "FAIL"
    assert "2 of 4 starts · 1 lost · 1 gained" in markdown(result)
    assert (
        result["counts"]["candidate_completion_passed"]
        == result["counts"]["baseline_completion_passed"]
        == 2
    )


def test_assignment_hashes_permit_settling_differences_only_across_builds(tmp_path):
    raw = example("clean")
    col = raw.samples["neighbor_x"].to_pylist()
    col[0] += 0.001
    import pyarrow as pa

    revised = replace(
        raw,
        samples=raw.samples.set_column(
            raw.samples.schema.get_field_index("neighbor_x"), "neighbor_x", pa.array(col)
        ),
    )
    left, right = tmp_path / "a", tmp_path / "b"
    replace(BASE, inputs=INPUTS).save(raw, left)
    updated = replace(NEXT, inputs=INPUTS, start="other-settled", scene="other-compiled")
    updated.save(revised, right)
    assert compare(left, right)["paired"] == 0
    result = compare(left, right, mode="simulator")
    assert result["verdict"] == "PASS"
    changes = result["cases"][0]["changes"]
    assert changes["recorded_start_changed"] and changes["recorded_scene_changed"]
    assert not changes["scene_changed"] and not changes["start_changed"]
    replace(updated, version=BASE.version).save(revised, tmp_path / "same")
    assert compare(left, tmp_path / "same")["paired"] == 0
    BASE.save(raw, tmp_path / "plain")
    NEXT.save(revised, tmp_path / "other")
    assert compare(tmp_path / "plain", tmp_path / "other", mode="simulator")["paired"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"platform": "another"},
        {"engine": "different"},
        {"seed": 19},
        {"inputs": None},
        {"policy": "new"},
        {"version": BASE.version},
        *[
            {"inputs": replace(INPUTS, **{field: "a" * 64})}
            for field in ("configuration_sha256", "start_sha256", "scene_sha256")
        ],
    ],
)
def test_simulator_inputs_cannot_override_conflicting_settings(tmp_path, change):
    left, right = tmp_path / "a", tmp_path / "b"
    replace(BASE, inputs=INPUTS).save(example("clean"), left)
    replace(replace(NEXT, inputs=INPUTS), **change).save(example("clean"), right)
    assert compare(left, right, mode="simulator")["paired"] == 0


def test_assignment_never_overrides_rules(tmp_path):
    original = example("clean")
    relaxed = replace(original, scenario=replace(original.scenario, max_displacement=0.2))
    for side, ctx, trace in (("a", BASE, original), ("b", NEXT, relaxed)):
        replace(ctx, inputs=INPUTS).save(trace, tmp_path / side)
    report = compare(tmp_path / "a", tmp_path / "b", mode="simulator")
    assert "rules" in report["cases"][0]["problem"]


@pytest.mark.parametrize("mixed", [True, False])
def test_second_version_and_source_start_in_cohort_checks(tmp_path, mixed):
    for i in range(2):
        version = "3.3.1" if mixed and i else NEXT.version
        for side, ctx in (("a", BASE), ("b", replace(NEXT, version=version))):
            replace(ctx, start=f"settled-{i}", seed=i if mixed else 0, inputs=INPUTS).save(
                example("clean"), tmp_path / side / str(i)
            )
    r = compare(tmp_path / "a", tmp_path / "b", mode="simulator")
    assert r["paired"] == r["transitions"]["completion"]["paired"] == 1
    assert r["verdict"] == "INSUFFICIENT_DATA"
    assert ("Mixed" if mixed else "Repeated") in r["cases"][1]["problem"]


def test_reject_invented_modes_and_versionless_recordings(tmp_path):
    save(example("clean"), tmp_path / "example")
    with pytest.raises(ValueError, match="mode"):
        compare(BEFORE, AFTER, mode="ignore")
    report = compare(tmp_path / "example", tmp_path / "example", mode="simulator")
    assert report["paired"] == 0


def test_invalid_fingerprints():
    with pytest.raises(ValueError, match="nonempty bytes"):
        SimulationInputs.from_bytes(start=b"", scene=b"x", configuration=b"y")
    with pytest.raises(ValueError, match="SHA-256"):
        replace(INPUTS, start_sha256="reset-5")


@pytest.mark.parametrize("version", ["unknown", "N/A", "?", "Unversioned"])
def test_unknown_build_never_establishes_compatibility(tmp_path, version):
    one, two = tmp_path / "one", tmp_path / "two"
    replace(BASE, version=version).save(example("clean"), one)
    NEXT.save(example("clean"), two)
    assert compare(one, one)["verdict"] == "INSUFFICIENT_DATA"
    assert compare(one, two, mode="simulator")["verdict"] == "INSUFFICIENT_DATA"


def test_same_display_name_cannot_hide_a_different_checkpoint(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    replace(BASE, checkpoint_revision="rev1").save(example("clean"), left)
    replace(NEXT, checkpoint_revision="rev2").save(example("clean"), right)
    result = compare(left, right, mode="simulator")
    row = result["cases"][0]
    assert result["paired"] == 0 and row["changes"]["checkpoint_changed"]
    assert row["changes"]["policy_changed"] and "checkpoint" in row["problem"]
