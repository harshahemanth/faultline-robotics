"""Offline checks on the real SmolVLA pilot and the camera diagnostic."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from faultline_robotics import Outcome
from faultline_robotics.cli import main
from faultline_robotics.libero import ACTIONS, BODIES, INTERVAL, POSES, rescore

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "examples/libero/3.3.7/smolvla/reset-00"
PAIR = ROOT / "examples/libero/3.3.7/camera-pair"


@pytest.fixture
def camera(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments/libero"))
    import cameras

    return cameras


def test_original_two_camera_pilot(camera):
    info = json.loads((PILOT / "libero.json").read_text())["run"]
    assert info["policy"] == camera.POLICY
    assert info["revision"] == camera.POLICY_REV
    assert info["weights_sha256"] == camera.WEIGHTS_SHA
    assert info["backbone_revision"] == camera.BACKBONE_REV
    assert info["assets_revision"] == camera.ASSETS_REV
    assert info["initial_state_sha256"] == camera.START
    assert info["seed"] == 1000 and info["reset_index"] == 0
    assert info["quiet_steps"] == 66 and info["n_action_steps"] == 10
    assert info["versions"]["mujoco"] == "3.3.7"
    assert info["device"] == "cpu" and info["platform"].startswith("Linux")
    # Hash the raw telemetry that a user can rescore without a model download.
    for name, expected in {
        "actions.parquet": "c5c5b742edce13b92418a227e337b6b68f5b2fb754d9fff5eca015e8b9e89dea",
        "poses.parquet": "c669461d0fcf835ce954e1f3f82e95b0e3be6fcbd0ab825bc01a697665778c42",
    }.items():
        with (PILOT / name).open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == expected

    report = rescore(PILOT)
    assert report.completion == report.constraint == report.verdict == Outcome.PASS
    assert not report.issues and report.first_observed is None
    assert report.controls == 204 and report.physics_samples == 5101
    assert report.max_displacement.body == "salad_dressing_1"
    assert report.max_displacement.step == 423
    assert report.max_displacement.peak_m == pytest.approx(3.8982177768e-9, abs=1e-16)


def test_pilot_raw_tables():
    actions = pq.ParquetFile(PILOT / "actions.parquet").read()
    poses = pq.ParquetFile(PILOT / "poses.parquet").read()
    assert np.array_equal(actions["control"].to_numpy(), np.arange(204))
    assert np.array_equal(poses["step"].to_numpy(), np.arange(204 * INTERVAL + 1))
    assert actions["is_success"].to_pylist() == [False] * 203 + [True]
    a = np.column_stack([actions[k].to_numpy() for k in ACTIONS.names[2:]])
    assert a.shape == (204, 7) and np.isfinite(a).all()
    assert (abs(a[:, :6]) <= 1).all()
    # Panda uses the sign of the gripper channel. Retain unclipped policy outputs.
    assert np.count_nonzero(abs(a[:, 6]) > 1) == 96
    p = np.column_stack([poses[k].to_numpy() for k in POSES.names[1:]])
    p = p.reshape(-1, len(BODIES), 7)
    distance = np.linalg.norm(p[:, :, :3] - p[0, :, :3], axis=-1)
    assert distance[-1, 0] == pytest.approx(0.502718483)
    assert np.max(p[:, 0, 2] - p[0, 0, 2]) == pytest.approx(0.228062724)
    assert distance[:, 1:].max() < 4e-9
    q = p[:, :, 3:]
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-10, rtol=0)
    # Chord distance stays well-conditioned at very small angles.
    q = q[:, 1:] / np.linalg.norm(q[:, 1:], axis=-1, keepdims=True)
    q = np.where((q * q[0]).sum(axis=-1, keepdims=True) < 0, -q, q)
    angle = 4 * np.arcsin(np.linalg.norm(q - q[0], axis=-1) / 2)
    assert angle.max() < 4e-10


def observation(camera):
    values = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    return {
        "observation.state": np.arange(8, dtype=np.float32),
        camera.CAMS[0]: values,
        camera.CAMS[1]: values + 41,
    }


def test_only_the_two_images_change(camera):
    obs = observation(camera)
    key = camera.fingerprint(obs)
    modified = camera.present(obs, "extra_180")
    assert modified["observation.state"] is obs["observation.state"]
    assert (
        camera.fingerprint(obs) == key == camera.fingerprint(camera.present(obs, "canonical"))
    )
    assert camera.fingerprint(modified) != key
    for name in camera.CAMS:
        np.testing.assert_array_equal(modified[name], np.rot90(obs[name], 2))
        assert modified[name].flags.c_contiguous
    assert camera.fingerprint(camera.present(modified, "extra_180")) == key


@pytest.mark.parametrize("bad", ["state", "flat", "dtype", "size", "unknown"])
def test_bad_camera_input_is_rejected(camera, bad):
    obs = observation(camera)
    key = camera.CAMS[1]
    if bad == "state":
        obs["observation.state"][1] = np.nan
    if bad == "flat":
        obs[key].fill(3)
    if bad == "dtype":
        obs[key] = obs[key].astype(float)
    if bad == "size":
        obs[key] = obs[key][:255]
    with pytest.raises(ValueError):
        camera.present(obs, "other" if bad == "unknown" else "canonical")


@pytest.fixture
def pair(camera, tmp_path):
    # Duplicate the same tables solely to exercise the matching logic.
    image = pytest.importorskip("PIL.Image")
    obs = observation(camera)
    for condition in camera.CONDITIONS:
        path = tmp_path / condition / "reset-00"
        episode = path / "episode"
        episode.mkdir(parents=True)
        for name in ("actions.parquet", "poses.parquet"):
            shutil.copyfile(PILOT / name, episode / name)
        meta = json.loads((PILOT / "libero.json").read_text())
        meta["run"].update(
            camera_condition=condition,
            initial_robot_state=obs["observation.state"].tolist(),
            initial_observation_sha256=camera.fingerprint(obs),
        )
        (episode / "libero.json").write_text(json.dumps(meta))
        presented = camera.present(obs, condition)
        for i, key in enumerate(camera.CAMS, 1):
            image.fromarray(presented[key]).save(path / f"camera{i}.png")
    return tmp_path


def test_matching_pair_recomputes_outcomes(camera, pair):
    for result in camera.check_pair(pair).values():
        assert result["controls"] == 204 and result["verdict"] == Outcome.PASS


@pytest.mark.parametrize("bad", ["orientation", "seed", "runtime", "state", "interrupted"])
def test_unmatched_or_partial_pair_is_rejected(camera, pair, bad):
    case = pair / "extra_180/reset-00"
    file = case / "episode/libero.json"
    data = json.loads(file.read_text())
    info = data["run"]
    if bad == "orientation":
        shutil.copyfile(pair / "canonical/reset-00/camera2.png", case / "camera2.png")
    elif bad == "seed":
        info["seed"] = 1234
    elif bad == "runtime":
        info["versions"]["torch"] = "other"
    elif bad == "state":
        info["initial_robot_state"][0] += 1
    elif bad == "interrupted":
        data["error"] = "interruption"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        camera.check_pair(pair)


def test_preserve_decisions_and_short_last_chunk(camera, pair):
    import observations
    from PIL import Image

    case = pair / "extra_180/reset-00"
    frames = case / "frames"
    frames.mkdir()
    states = [{"step": i, "state": list(range(i, i + 8))} for i in range(205)]
    (frames / "states.jsonl").write_text("".join(json.dumps(r) + "\n" for r in states))
    original = observation(camera)
    pixels = np.concatenate([original[name] for name in camera.CAMS], axis=1)
    for i in range(0, 204, 10):
        Image.fromarray(pixels + i).save(frames / f"{i:03d}.png")
    observations.archive(case)
    rows = list(observations.decisions(case))
    assert len(rows) == 21 and rows[-1][:2] == (200, 4)
    for i, n, obs in rows:
        assert n == min(10, 204 - i)
        np.testing.assert_array_equal(obs["observation.state"], states[i]["state"])
        for name in camera.CAMS:
            np.testing.assert_array_equal(obs[name], np.rot90(original[name] + i, 2))
    with pytest.raises(FileExistsError):
        observations.archive(case)
    table = case / "decisions.parquet"
    data = pq.ParquetFile(table).read()
    pq.write_table(data.slice(1), table)
    with pytest.raises(ValueError, match="missing decision"):
        list(observations.decisions(case))


def test_missing_observation_blocks_archive(camera, pair):
    import observations

    case = pair / "canonical/reset-00"
    frames = case / "frames"
    frames.mkdir()
    (frames / "states.jsonl").write_text('{"step": 0}\n{"step": 2}\n')
    with pytest.raises(ValueError, match="robot observations"):
        observations.archive(case)
    assert not (case / "decisions.parquet").exists()


def test_saved_pair_has_matching_starts_and_control_counts(camera):
    # Numeric recordings are sufficient to rescore the episodes. The image
    # comparisons in check_pair run on locally generated RGB fixtures above.
    predictions = json.loads((PAIR / "predictions.json").read_text())["conditions"]
    identity = []
    for condition, count, controls in [("canonical", 14, 131), ("extra_180", 28, 280)]:
        case = PAIR / condition / "reset-00"
        path = case / "episode"
        info = json.loads((path / "libero.json").read_text())["run"]
        assert info["camera_condition"] == condition
        assert info["initial_state_sha256"] == camera.START
        assert info["revision"] == camera.POLICY_REV
        assert info["weights_sha256"] == camera.WEIGHTS_SHA
        assert info["seed"] == 1000
        poses = next(pq.ParquetFile(path / "poses.parquet").iter_batches(batch_size=1))
        first_state = json.loads((case / "frames/states.jsonl").read_text().splitlines()[0])
        assert first_state["step"] == 0
        np.testing.assert_array_equal(first_state["state"], info["initial_robot_state"])
        identity.append(
            (
                info["initial_observation_sha256"],
                info["initial_robot_state"],
                info["platform"],
                info["versions"],
                poses.to_pydict(),
            )
        )
        assert pq.ParquetFile(path / "actions.parquet").metadata.num_rows == controls
        assert predictions[condition]["decisions"] == count
        assert (
            predictions[condition]["controls"]
            == predictions[condition]["exact_controls"]
            == controls
        )
        assert predictions[condition]["max_abs_difference"] == 0
    assert identity[0] == identity[1]


def test_saved_pair_matches_the_report(camera):
    expected = json.loads((PAIR / "camera-pair.json").read_text())
    assert set(expected) == set(camera.CONDITIONS)
    for condition in camera.CONDITIONS:
        report = rescore(PAIR / condition / "reset-00/episode")
        assert not report.issues
        assert expected[condition] == {
            "completion": report.completion,
            "constraint": report.constraint,
            "verdict": report.verdict,
            "controls": report.controls,
        }


@pytest.mark.parametrize(
    ("condition", "expected", "first", "closing", "rise", "span", "code"),
    [
        ("canonical", Outcome.PASS, 46, 76, 0.220311454, 78.491, 0),
        ("extra_180", Outcome.FAIL, 0, 280, 0.0, 8.423, 1),
    ],
)
def test_saved_camera_verdict_and_motion(
    capsys, condition, expected, first, closing, rise, span, code
):
    case = PAIR / condition / "reset-00"
    path = case / "episode"
    report = rescore(path)
    assert not report.issues and report.constraint == Outcome.PASS
    assert report.completion == report.verdict == expected
    assert report.task_motion.first_close_control == first
    assert report.task_motion.close_commands == closing
    assert report.task_motion.peak_rise_m == pytest.approx(rise, abs=1e-9)
    states = [json.loads(r) for r in (case / "frames/states.jsonl").read_text().splitlines()]
    assert [r["step"] for r in states] == list(range(report.controls + 1))
    joints = states[10]["state"][-2:]
    assert 1000 * (joints[0] - joints[1]) == pytest.approx(span, abs=0.001)
    assert main(["rescore", str(path)]) == code
    output = capsys.readouterr().out
    assert f"Gripper close commands {closing}/{report.controls}" in output
    if expected == Outcome.FAIL:
        assert "No LIBERO success by the 14.00 s time limit" in output
        assert "Peak target rise <0.001 mm" in output
    else:
        assert "LIBERO reported success at 6.55 s" in output
