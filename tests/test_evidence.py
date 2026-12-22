"""An observed failure survives incomplete evidence in the same check."""

import math

import pytest

from faultline_robotics import Outcome, Recorder, Scenario, load, save, score


def episode(samples):
    scenario = Scenario(steps=4, goal=(0, 0, 0), hold_steps=2)
    recorder = Recorder(scenario, source="synthetic/evidence", settled=True)
    for step, x, released in samples:
        recorder.capture(
            step,
            target_xyz=None if x is None else (x, 0, 0),
            released=released,
            neighbor_xyz=(1, 0, 0),
            neighbor_wxyz=(1, 0, 0, 0),
        )
    return recorder.finish()


@pytest.mark.parametrize(
    "samples",
    [
        [(0, 1, False), (1, 1, False), (2, 0, False)],  # truncated after a known miss
        [(0, 1, False), (2, 0, True), (3, 1, True)],  # earlier gap
        [(0, 1, False), (1, math.nan, True), (2, 1, True), (3, 0, True)],
        [(0, 1, False), (1, 1, False), (2, 1, None), (3, 0, True)],
        [(0, 1, False), (1, 1, False), (2, None, False), (3, 0, True)],
    ],
)
def test_known_failure_with_missing_data(samples):
    result = score(episode(samples))
    assert result.completion == result.verdict == Outcome.FAIL
    assert result.issues


@pytest.mark.parametrize(
    "samples",
    [
        [(0, 1, False), (1, 1, False)],  # no samples in the planned hold window
        [(0, 1, False), (1, 1, False), (3, 0, True)],  # missing first hold step
        [(0, 1, False), (1, 1, False), (2, 0, None), (3, 0, True)],
        [(0, 1, False), (1, 1, False), (2, math.inf, True), (3, 0, True)],
    ],
)
def test_incomplete_evidence_without_known_failure(samples):
    result = score(episode(samples))
    assert result.completion == result.verdict == Outcome.INSUFFICIENT_DATA
    assert result.issues


def test_partial_coordinates_round_trip(tmp_path):
    recorder = Recorder(
        Scenario(steps=2, goal=(0, 0, 0), hold_steps=1),
        source="synthetic/partial",
        settled=True,
    )
    for step in range(2):
        recorder.capture(
            step,
            target_xyz=(0, 0, 0),
            released=True,
            neighbor_xyz=(0, None if step else 0, 0),
            neighbor_wxyz=(1, 0, 0, 0),
        )
    save(recorder.finish(), tmp_path / "partial")
    trace = load(tmp_path / "partial")
    assert trace.samples["neighbor_y"].to_pylist() == [0.0, None]
    assert score(trace).constraint == Outcome.INSUFFICIENT_DATA
