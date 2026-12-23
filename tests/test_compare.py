"""Comparison integrity, grouped counts and offline report surfaces."""

import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pytest

from faultline_robotics import Context, compare, save
from faultline_robotics.cli import main
from faultline_robotics.demo import example
from faultline_robotics.evidence import inspect_episode
from faultline_robotics.reporting import junit, markdown, save_report
from faultline_robotics.webview import standalone

LIBERO = Path(__file__).resolve().parents[1] / "examples" / "libero"
PAIRS = LIBERO / "3.3.7"
CTX = Context("MuJoCo", "3.3.7", "Linux x64", "scene", "start", 3, "foo")


def pair(root, before="clean", after="transient"):
    a, b = root / "a", root / "b"
    save(example(before), a)
    save(example(after), b)
    return a, b


@pytest.fixture(scope="module")
def regression_report():
    return compare(PAIRS / "B", PAIRS / "A", min_pairs=2, workers=2)


@pytest.fixture(scope="module")
def improvement_report():
    return compare(PAIRS / "A", PAIRS / "B")


def test_parallel_comparison_matches_serial(regression_report):
    assert regression_report == compare(PAIRS / "B", PAIRS / "A", min_pairs=2)


def test_both_placements_succeed_but_both_constraints_regress(regression_report):
    counts = regression_report["counts"]
    assert regression_report["verdict"] == "FAIL"
    assert counts["candidate_completion_passed"] == 2
    assert counts["candidate_constraint_passed"] == 0
    assert counts["regressed"] == regression_report["paired"] == 2
    assert all(case["regressions"] == ["constraint"] for case in regression_report["cases"])


def test_first_violation_maps_to_control_time(regression_report):
    violation = regression_report["cases"][0]["candidate"]["first_observed"]
    assert violation["seconds"] == 6.264
    assert violation["control"] == 125


def test_curve_preserves_first_violation_and_peak_after_recovery(regression_report):
    candidate = regression_report["cases"][1]["candidate"]
    assert candidate["first_observed"]["step"] == 3236
    assert candidate["peak_mm"] == pytest.approx(13.505, abs=0.001)
    assert candidate["last_mm"] < 10
    assert {3236, candidate["peak_step"]} <= {step for step, _ in candidate["movement"]}


def test_reversing_pair_direction_counts_improvements(improvement_report):
    assert improvement_report["verdict"] == "PASS"
    assert improvement_report["counts"]["improved"] == 2


def test_markdown_identifies_baseline_and_event_time(improvement_report, regression_report):
    assert "Baseline salad_dressing" in markdown(improvement_report)
    assert "6.2640 s" in markdown(regression_report)


def test_camera_change_and_runtime_mismatch():
    a, b = [
        PAIRS / "camera-pair" / name / "reset-00" / "episode"
        for name in ("canonical", "extra_180")
    ]
    result = compare(a, b)
    assert result["labels"]["baseline"] != result["labels"]["candidate"]
    assert result["cases"][0]["regressions"] == ["completion"]
    row = result["cases"][0]
    assert row["baseline"]["task"]["elapsed_s"] == 6.55
    assert row["candidate"]["task"]["elapsed_s"] == 14
    assert row["candidate"]["task"]["close_commands"] == 280
    assert row["baseline"]["task"]["close_commands"] == 76
    assert max(mm for _, mm in row["baseline"]["lift"]) == pytest.approx(220.31145, abs=0.001)
    assert max(mm for _, mm in row["candidate"]["lift"]) < 0.001
    assert "280/280 close commands" in markdown(result)
    report = compare(PAIRS / "A", LIBERO / "3.17.0" / "B")
    assert report["verdict"] == "INSUFFICIENT_DATA"
    assert report["counts"]["inconclusive"] == 2
    assert "Simulator" in report["cases"][0]["problem"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("platform", "unknown"),
        ("robosuite", "changed"),
        ("torch", "changed"),
        ("python", "changed"),
        ("seed", 1),
        ("quiet_steps", 0),
        ("reset_index", 4),
        ("action_mode", "absolute"),
        ("weights_sha256", "z" * 64),
        ("initial_state_sha256", "0" * 64),
        ("numpy", None),
        ("lerobot_source", "other"),
        ("bddl_sha256", "0" * 64),
        ("starts_sha256", "0" * 64),
        ("train_initial_states", "overlap"),
    ],
)
def test_libero_changed_metadata(tmp_path, key, value):
    a = PAIRS / "A" / "reset-03"
    b = tmp_path / "copy"
    shutil.copytree(PAIRS / "B" / "reset-03", b)
    file = b / "libero.json"
    meta = json.loads(file.read_text())
    meta["run"][key] = [meta["run"]["initial_state_sha256"]] if value == "overlap" else value
    file.write_text(json.dumps(meta))
    result = compare(a, b, gate="regressions")
    assert result["paired"] == 0
    assert result["verdict"] == "INSUFFICIENT_DATA"


def test_repeated_start_excludes_pair_even_if_renamed(tmp_path):
    for path in ("A", "B"):
        for case in ("first", "renamed"):
            shutil.copytree(PAIRS / path / "reset-03", tmp_path / path / case)
    result = compare(tmp_path / "A", tmp_path / "B")
    assert result["paired"] == 1
    assert result["cases"][1]["problem"] == "Repeated start"
    assert result["verdict"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize(
    ("before", "after", "expected", "all_status", "regressions"),
    [
        ("clean", "clean", "unchanged", "PASS", "PASS"),
        ("clean", "tip", "regressed", "FAIL", "FAIL"),
        ("clean", "miss", "regressed", "FAIL", "FAIL"),
        ("bump", "bump", "still_failing", "FAIL", "PASS"),
        ("tip", "clean", "improved", "PASS", "PASS"),
        ("bump", "miss", "regressed", "FAIL", "FAIL"),
        ("missing", "miss", "inconclusive", "INSUFFICIENT_DATA", "INSUFFICIENT_DATA"),
        ("bump", "missing", "inconclusive", "INSUFFICIENT_DATA", "INSUFFICIENT_DATA"),
    ],
)
def test_gate_and_junit(tmp_path, before, after, expected, all_status, regressions):
    paths = pair(tmp_path, before, after)
    (paths[1] / "report.json").write_text('{"verdict":"PASS"}')
    for gate, status in (("all", all_status), ("regressions", regressions)):
        result = compare(*paths, gate=gate)
        assert result["verdict"] == status
        assert result["cases"][0]["change"] == expected
        if before == "bump" and after == "miss":
            row = result["cases"][0]
            assert row["improvements"] == ["constraint"]
            assert row["regressions"] == ["completion"]
        junit_report = ET.fromstring(junit(result))
        if status == "INSUFFICIENT_DATA":
            assert int(junit_report.get("errors")) > 0
        else:
            assert int(junit_report.get("failures")) == int(status == "FAIL")


def test_union_and_minimum(tmp_path):
    for side, case in (("a", "one"), ("b", "two"), ("b", "one"), ("a", "three")):
        save(example("clean"), tmp_path / side / case)
    result = compare(tmp_path / "a", tmp_path / "b", min_pairs=3)
    assert result["total"] == 3 and result["paired"] == 1
    assert result["counts"]["inconclusive"] == 2
    assert result["verdict"] == "INSUFFICIENT_DATA"
    assert ET.fromstring(junit(result)).get("errors") == "3"
    both = compare(tmp_path / "a" / "one", tmp_path / "b" / "one", min_pairs=2)
    assert both["verdict"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("command", ["compare", "sweep"])
def test_gate_help_warns_about_motion_that_already_failed(command, capsys):
    with pytest.raises(SystemExit) as exit_code:
        main([command, "--help"])
    assert exit_code.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "all (default)" in help_text
    assert "larger movement can pass if the same check already failed" in help_text


def test_a_larger_motion_is_blocked_by_default_but_can_pass_regressions(tmp_path, capsys):
    trace = example("clean")
    paths = [tmp_path / "baseline", tmp_path / "candidate"]
    for path, distance in zip(paths, (0.012, 0.040), strict=True):
        rows = trace.samples
        x = rows["neighbor_x"].to_pylist()
        x[42] += distance
        moved = rows.set_column(
            rows.schema.get_field_index("neighbor_x"), "neighbor_x", pa.array(x)
        )
        save(replace(trace, samples=moved), path)

    args = ["compare", *map(str, paths)]
    assert main(args) == 1
    assert "Gate `all`" in capsys.readouterr().out
    assert main([*args, "--gate", "regressions"]) == 0
    assert "Candidate failures remain" in capsys.readouterr().out
    report = compare(*paths, gate="regressions")
    case = report["cases"][0]
    assert report["verdict"] == "PASS"
    assert case["change"] == "still_failing"
    assert case["baseline"]["peak_mm"] == pytest.approx(12)
    assert case["candidate"]["peak_mm"] == pytest.approx(40)
    assert case["candidate"]["verdict"] == "FAIL"


@pytest.mark.parametrize(
    "param",
    [
        {"min_pairs": False},
        {"min_pairs": 0},
        {"min_pairs": 10001},
        {"gate": "invalid"},
        {"workers": 0},
        {"workers": 17},
        {"workers": True},
    ],
)
def test_options(tmp_path, param):
    with pytest.raises(ValueError):
        compare(tmp_path, tmp_path, **param)


def test_bad_samples_and_paths(tmp_path):
    with pytest.raises(ValueError, match="Empty"):
        compare(tmp_path, tmp_path)
    a, b = pair(tmp_path)
    (b / "states.parquet").write_bytes(b"not parquet")
    report = compare(a, b)
    assert report["verdict"] == "INSUFFICIENT_DATA"
    assert str(tmp_path) not in json.dumps(report)
    (b / "states.parquet").unlink()
    (b / "states.parquet").symlink_to(a / "states.parquet")
    assert compare(a, b)["paired"] == 0
    (tmp_path / "link").symlink_to(a)
    with pytest.raises(ValueError):
        compare(tmp_path, tmp_path)


@pytest.mark.parametrize("field", ["version", "scene", "engine", "platform", "seed", "start"])
def test_user_context_identity(tmp_path, field):
    a, b = tmp_path / "a", tmp_path / "b"
    CTX.save(example("clean"), a)
    replace(CTX, **{field: 123 if field == "seed" else "changed"}).save(example("clean"), b)
    assert compare(a, b)["verdict"] == "INSUFFICIENT_DATA"


def test_changed_rule_initial_measurement_or_mixed_policy(tmp_path):
    trace = example("clean")
    CTX.save(trace, tmp_path / "a" / "x")
    changed = replace(trace, scenario=replace(trace.scenario, max_rotation=0.25))
    CTX.save(changed, tmp_path / "rule")
    column = trace.samples["target_x"].to_pylist()
    column[0] += 0.01
    index = trace.samples.schema.get_field_index("target_x")
    alt = replace(trace, samples=trace.samples.set_column(index, "target_x", pa.array(column)))
    CTX.save(alt, tmp_path / "pose")
    for case in ("rule", "pose"):
        assert compare(tmp_path / "a" / "x", tmp_path / case)["paired"] == 0
    replace(CTX, policy="b").save(trace, tmp_path / "b" / "x")
    for path, identifier in (("a", "foo"), ("b", "c")):
        replace(CTX, policy=identifier, start="new").save(trace, tmp_path / path / "y")
    result = compare(tmp_path / "a", tmp_path / "b")
    assert result["cases"][1]["problem"] == "Mixed runtimes or policies"


def test_missing_provenance_and_malformed_start(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    save(replace(example("clean"), source="external"), a)
    save(example("clean"), b)
    assert "context.json" in compare(a, b)["cases"][0]["problem"]
    for file in ("context.json", "start.json"):
        path = a / file
        path.write_text("[]")
        assert compare(a, b)["paired"] == 0
        path.unlink()


def test_short_excursion_and_cli_files(tmp_path, capsys):
    a, b = pair(tmp_path)
    out = tmp_path / "reports"
    args = ["compare", str(a), str(b), "--json", "--out", str(out)]
    assert main(args) == 1
    data = json.loads(capsys.readouterr().out)
    assert set(p.name for p in out.iterdir()) == {
        "comparison.json",
        "summary.md",
        "junit.xml",
        "index.html",
    }
    assert json.loads((out / "comparison.json").read_text()) == data
    assert [42, 25.0] in data["cases"][0]["candidate"]["movement"]
    assert data["cases"][0]["candidate"]["last_mm"] == 0
    assert "faultline.comparison/1" in (out / "index.html").read_text()
    assert main(args) == 2
    assert main(["compare", str(a), str(a), "--min-pairs", "2"]) == 2
    assert main(["compare", str(a), str(a)]) == 0
    assert main(["compare", str(a), str(b), "--clip", "no.mp4"]) == 2


def test_window_and_unsafe_text(tmp_path):
    a, b = pair(tmp_path)
    evidence = inspect_episode(b)
    assert evidence.window(radius=0) == [[42, 25]]
    assert evidence.window(100, radius=1) == [[99, 0], [100, 0]]
    for bad in (101, -1, True):
        with pytest.raises(ValueError):
            evidence.window(radius=bad)
    result = compare(a, b)
    result["cases"][0]["case"] = "</script><img onerror='bad'> | @alice\n\x05"
    rendered = standalone(result)
    assert "</script><img" not in rendered and "<img onerror=" not in rendered
    assert "connect-src 'none'" in rendered and "http://localhost" not in rendered
    assert "@alice" not in markdown(result)
    assert ET.fromstring(junit(result)).get("failures") == "1"
    assert "<!--DATA-->" not in rendered
    assert "innerHTML" not in rendered


def test_embedded_video_is_explicit(tmp_path):
    report = compare(*pair(tmp_path))
    bad = tmp_path / "clip.mp4"
    bad.write_text("123456789abcdefg")
    with pytest.raises(ValueError, match="MP4"):
        save_report(report, tmp_path / "reports", clip=bad)
    assert not (tmp_path / "reports").exists()
    good = LIBERO.parents[1] / "docs" / "measurements" / "libero-reset-03-337.mp4"
    rendered = standalone(report, clip=good)
    assert good.name in rendered and len(rendered) > good.stat().st_size
