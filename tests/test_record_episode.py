"""Exercise the recorder example as a user would from the checkout."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from faultline_robotics import Outcome, compare, load, score

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "record_episode.py"


def test_record_episode_example(tmp_path, monkeypatch):
    output = tmp_path / "episode"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(output)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    trace = load(output)
    report = score(trace)
    assert trace.scenario.neighbor == "bottle"
    assert trace.samples.num_rows == 101
    assert report.completion == Outcome.PASS
    assert report.constraint == report.verdict == Outcome.FAIL
    assert report.first_observed.step == 42
    assert report.first_observed.value == pytest.approx(0.012)
    assert not report.issues


def test_record_pair_and_compare(tmp_path, monkeypatch):
    root = tmp_path / "my runs"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--pair", str(root)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    baseline, candidate = root / "baseline", root / "candidate"
    for side in (baseline, candidate):
        episode = side / "placement"
        assert {f.name for f in episode.iterdir()} == {
            "manifest.json",
            "states.parquet",
            "context.json",
        }
        assert load(episode).samples.num_rows == 101
    report = compare(baseline, candidate)
    assert report["verdict"] == "PASS"
    assert report["paired"] == report["counts"]["improved"] == 1
    case = report["cases"][0]
    assert case["case"] == "placement"
    assert case["baseline"]["first_observed"]["step"] == 42
    assert case["candidate"]["first_observed"] is None
    assert compare(candidate, baseline)["verdict"] == "FAIL"

    # Matching directory names alone must not qualify different starts as a pair.
    path = candidate / "placement" / "context.json"
    context = json.loads(path.read_text())
    context["seed"] += 1
    path.write_text(json.dumps(context))
    assert compare(baseline, candidate)["verdict"] == "INSUFFICIENT_DATA"


def test_record_pair_preserves_existing_output(tmp_path, monkeypatch):
    sentinel = tmp_path / "keep"
    sentinel.write_text("existing run")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--pair", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_text() == "existing run"
