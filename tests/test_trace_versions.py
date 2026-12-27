"""Wire-format tests against files and scores from the released 0.1.0a6 wheel."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from faultline_robotics import (
    EpisodeEnd,
    MotionLimit,
    Rule,
    Task,
    TaskRecorder,
    compare,
    load,
    save,
    score,
)
from faultline_robotics.cli import main

A6 = Path(__file__).parent / "fixtures" / "a6"
EXPECTED = json.loads((A6 / "expected.json").read_text())
VERSIONS = ("v1", "v2", "v3", "v4")
A6_WHEEL_SHA256 = "15ad2786662f632102a5cec5954e8d4fef0f7ca62bf3a381b7da74e726e9a1ae"


def test_a6_inputs_are_original():
    for line in (A6 / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((A6 / name).read_bytes()).hexdigest() == digest, name


def _measurements(value):
    # Only allow floating-point roundoff in measured magnitudes. Verdicts, thresholds,
    # reported step indices and missing evidence must agree exactly across platforms.
    if isinstance(value, list):
        return [_measurements(item) for item in value]
    if isinstance(value, dict):
        return {
            key: pytest.approx(v, rel=1e-12, abs=1e-15)
            if key in {"value", "last", "peak"} and isinstance(v, float)
            else _measurements(v)
            for key, v in value.items()
        }
    return value


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_a6_recording_retains_its_score_and_wire_format(version, side, tmp_path):
    original = A6 / version / side
    trace = load(original)
    actual = json.loads(json.dumps(asdict(score(trace)), allow_nan=False))
    assert actual == _measurements(EXPECTED[version][side])
    copy = tmp_path / "resaved"
    save(trace, copy)
    # Byte equality includes the v4 stop flag and absence of v5 and terminal fields.
    assert (copy / "manifest.json").read_bytes() == (original / "manifest.json").read_bytes()
    # Parquet encodings can differ between PyArrow releases.
    assert pq.read_table(copy / "states.parquet").equals(
        pq.read_table(original / "states.parquet")
    )
    assert score(load(copy)) == score(trace)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("gate", ["all", "regressions"])
def test_a6_pair_retains_its_comparison(version, gate):
    pair = A6 / version
    expected = EXPECTED[version]
    kwargs = {"follow_up_seconds": 1} if version == "v4" else {}
    result = compare(pair / "baseline", pair / "candidate", gate=gate, **kwargs)
    assert result["paired"] == 1
    assert {k: result[k] for k in expected["comparison"]} == expected["comparison"]
    row = result["cases"][0]
    assert row["regressions"] == expected["regressions"]
    assert "constraint_changes" not in row and "first_new_constraint" not in row
    if version == "v4":
        assert compare(pair / "baseline", pair / "candidate")["verdict"] == "PASS"
        for side in ("baseline", "candidate"):
            assert row[side]["follow_up"] == expected["follow_up"][side]


def custom_trace(mode="fixed"):
    task = Task(
        steps=5,
        control_interval=2,
        completion_id="delivered",
        protected=(MotionLimit("carton"),),
        rules=(Rule("closed", "1"),),
        early_success_key="ok" if mode == "terminal" else None,
        stop_on_success=mode == "first",
    )
    recorder = TaskRecorder(task, settled=True, source="contract test")
    for step in range(5 if mode == "fixed" else 3):
        recorder.capture(
            step,
            completed=step >= 2,
            poses={"carton": ((0, 0, 0), (1, 0, 0, 0))},
            readings={"closed": step != 1},
        )
    end = EpisodeEnd(2, True, False, True) if mode == "terminal" else None
    return recorder.finish(end=end)


@pytest.mark.parametrize("mode", ["fixed", "terminal", "first"])
def test_rules_always_use_v5_even_when_stopping_early(mode, tmp_path):
    trace = custom_trace(mode)
    path = tmp_path / mode
    save(trace, path)
    meta = json.loads((path / "manifest.json").read_text())
    assert meta["schema"] == "faultline.trace/5"
    assert meta["scenario"]["stop_on_success"] is (mode == "first")
    assert meta["scenario"]["early_success_key"] == ("ok" if mode == "terminal" else None)
    assert meta["end"] == (asdict(trace.end) if trace.end else None)
    restored = load(path)
    assert restored.scenario == trace.scenario
    assert restored.end == trace.end
    result = score(restored)
    assert result == score(trace)
    assert result.completion == "PASS" and result.constraint == "FAIL"
    assert result.first_observed.step == 1


def _run_a6(tmp_path, code):
    if not (archive := os.environ.get("FAULTLINE_A6_WHEEL")):
        pytest.skip("Set FAULTLINE_A6_WHEEL to run the released reader (enabled in CI)")
    wheel = Path(archive).resolve()
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == A6_WHEEL_SHA256
    # Ignore the checkout and PYTHONPATH. Check the import location as well as the digest.
    reader = """
import json
import sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from faultline_robotics import compare, load, score
from faultline_robotics.cli import main
assert sys.modules["faultline_robotics"].__file__.startswith(sys.argv[1])
originals = Path(sys.argv[2])
assert load(originals / "v4/baseline").scenario.stop_on_success
"""
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", reader + code, wheel, A6.resolve()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_published_a6_reads_new_v1_to_v4_and_agrees_on_complete_comparisons(tmp_path):
    expected = {}
    for version in VERSIONS:
        pair = A6 / version
        for side in ("baseline", "candidate"):
            original = load(pair / side)
            save(original, tmp_path / version / side)
            expected[f"{version}/{side}"] = asdict(score(original))
        kwargs = {"follow_up_seconds": 1} if version == "v4" else {}
        expected[version] = compare(pair / "baseline", pair / "candidate", **kwargs)
    # Score newly written core files. Compare the original pairs, whose
    # follow-up evidence is bound to the original bytes of the Parquet file.
    result = _run_a6(
        tmp_path,
        """
reports = {}
for version in ("v1", "v2", "v3", "v4"):
    for side in ("baseline", "candidate"):
        key = f"{version}/{side}"
        reports[key] = asdict(score(load(key)))
    pair = originals / version
    kwargs = {"follow_up_seconds": 1} if version == "v4" else {}
    reports[version] = compare(pair / "baseline", pair / "candidate", **kwargs)
print(json.dumps(reports, allow_nan=False))
""",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == json.loads(json.dumps(expected, allow_nan=False))


@pytest.mark.parametrize("mode", ["fixed", "terminal", "first"])
def test_published_a6_rejects_v5_before_scoring(mode, tmp_path):
    save(custom_trace(mode), tmp_path / "v5")
    result = _run_a6(
        tmp_path,
        """
try:
    load("v5")
except ValueError as exc:
    assert str(exc) == "Unsupported trace schema"
else:
    raise AssertionError("a6 misread a custom check as an earlier format")
sys.exit(main(["rescore", "v5", "--json"]))
""",
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "Unsupported trace schema" in result.stderr


@pytest.mark.parametrize(("original", "wrong"), permutations((*VERSIONS, "v5"), 2))
def test_every_wrong_label_is_rejected_before_parquet(original, wrong, tmp_path):
    if original == "v5":
        source = tmp_path / "custom"
        save(custom_trace("first"), source)
    else:
        source = A6 / original / "candidate"
    meta = json.loads((source / "manifest.json").read_text())
    meta["schema"] = f"faultline.trace/{wrong[1]}"
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=meta["schema"]):
        load(tmp_path)


def test_old_custom_v4_is_never_automatically_upgraded(tmp_path, capsys):
    source = tmp_path / "original"
    save(custom_trace("terminal"), source)
    manifest = source / "manifest.json"
    old = json.loads(manifest.read_text())
    old["schema"] = "faultline.trace/4"
    del old["scenario"]["stop_on_success"]  # Exact pre-release custom v4 field set.
    manifest.write_text(json.dumps(old))
    contents = {file.name: file.read_bytes() for file in source.iterdir()}
    with pytest.raises(ValueError, match="first-success.*custom checks.*faultline.trace/5"):
        load(source)
    assert main(["rescore", str(source), "--json"]) == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout and "Do not relabel" in stderr
    report = compare(source, source)
    assert report["verdict"] == "INSUFFICIENT_DATA" and report["paired"] == 0
    assert "faultline.trace/4" in report["cases"][0]["problem"]
    assert {file.name: file.read_bytes() for file in source.iterdir()} == contents
    # Replacing only the label cannot create a valid v5 recording either.
    (tmp_path / "manifest.json").write_text(json.dumps({**old, "schema": "faultline.trace/5"}))
    with pytest.raises(ValueError, match="faultline.trace/5"):
        load(tmp_path)


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_reject_misplaced_rule_columns_even_when_manifest_is_valid(tmp_path, version):
    source = tmp_path / "custom"
    save(custom_trace("first"), source)
    real = A6 / "v4" / "baseline"
    if version == "v4":
        meta = (real / "manifest.json").read_bytes()
        samples = pq.read_table(real / "states.parquet")
        samples = samples.append_column("closed.reading", samples["completed"])
    else:
        meta = (source / "manifest.json").read_bytes()
        samples = pq.read_table(source / "states.parquet").drop(["closed.reading"])
    (tmp_path / "manifest.json").write_bytes(meta)
    pq.write_table(samples, tmp_path / "states.parquet")
    with pytest.raises(ValueError, match="Incompatible states.parquet schema"):
        load(tmp_path)


@pytest.mark.parametrize("label", [None, "faultline.trace/6", 5, ["faultline.trace/4"]])
def test_unknown_label_never_falls_back_to_the_payload(label, tmp_path):
    meta = json.loads((A6 / "v4/candidate/manifest.json").read_text())
    meta["schema"] = label
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Unsupported trace schema"):
        load(tmp_path)


def test_reject_duplicate_schema_keys_even_if_the_last_one_is_valid(tmp_path):
    text = (A6 / "v4/candidate/manifest.json").read_text()
    (tmp_path / "manifest.json").write_text('{"schema":"faultline.trace/5",' + text[1:])
    with pytest.raises(ValueError, match="Duplicate field"):
        load(tmp_path)


def test_valid_v4_payload_requires_an_explicit_label(tmp_path):
    source = A6 / "v4/candidate"
    meta = json.loads((source / "manifest.json").read_text())
    del meta["schema"]
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    (tmp_path / "states.parquet").write_bytes((source / "states.parquet").read_bytes())
    with pytest.raises(ValueError, match="Unsupported trace schema"):
        load(tmp_path)
