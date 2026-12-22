"""Offline checks for the fixed, paired ACT experiment and published evidence."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from faultline_robotics.libero import BODIES, INTERVAL, rescore, save_episode
from faultline_robotics.scoring import Outcome

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/libero"
EXAMPLES = ROOT / "examples/libero/3.17.0"


@pytest.fixture
def paired(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    import compare

    return compare


def test_published_pair_and_checkpoint_identity(paired):
    path = ROOT / "docs/measurements"
    summary = json.loads((path / "libero-act-pairs.json").read_text())
    repeat = json.loads((path / "libero-act-reruns.json").read_text())
    assert summary["required_pairs"] == summary["complete_pairs"] == 20
    assert not summary["incomplete"]
    row = summary["episodes"][2]
    assert row["index"] == 3
    for label in ("A", "B"):
        example = EXAMPLES / label / "reset-03"
        checkpoint = EXPERIMENT / "checkpoints" / label
        sha = hashlib.sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest()
        assert sha == paired.WEIGHTS[label] == summary["weights_sha256"][label]
        assert sha == json.loads((checkpoint / "model.json").read_text())["weights_sha256"]
        for name in ("poses.parquet", "actions.parquet", "inputs.npy", "libero.json"):
            assert (
                hashlib.sha256((example / name).read_bytes()).hexdigest()
                == repeat[label]["reference"][name]
            )
        identity, build, data = paired.read_episode(example, 3, label)
        assert identity == (row["initial_state_sha256"], row["settled_poses_sha256"])
        assert build == summary["runtime"]
        assert data["verdict"] == row[label]["verdict"]
        assert data["peak_neighbor_displacement_mm"] == pytest.approx(
            row[label]["peak_neighbor_displacement_mm"]
        )
    a, b = (rescore(EXAMPLES / label / "reset-03") for label in "AB")
    assert a.completion == b.completion == Outcome.PASS
    assert a.constraint == Outcome.FAIL and b.constraint == Outcome.PASS
    assert a.first_body == "salad_dressing_1" and a.first_observed.step == 3132


def test_missing_pairs_withhold_comparison(paired, tmp_path):
    result = paired.compare(tmp_path, tmp_path)
    assert result["complete_pairs"] == 0 and len(result["incomplete"]) == 20
    assert "paired" not in result and "counts" not in result


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 0),
        ("initial_state_sha256", "other"),
        ("weights_sha256", "swapped"),
        ("split", "dev"),
        ("quiet_steps", 24),
        ("train_initial_states", []),
        ("mujoco", None),
    ],
)
def test_rejects_mismatched_provenance(paired, tmp_path, field, value):
    example = EXAMPLES / "A" / "reset-03"
    for name in ("poses.parquet", "actions.parquet"):
        (tmp_path / name).symlink_to(example / name)
    info = json.loads((example / "libero.json").read_text())
    info["run"][field] = value
    (tmp_path / "libero.json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        paired.read_episode(tmp_path, 3, "A")


def test_complete_pairs_ignore_cached_verdict_and_detect_mismatched_baseline(paired, tmp_path):
    for label in ("A", "B"):
        info = json.loads((EXAMPLES / label / "reset-03/libero.json").read_text())["run"]
        for i in paired.SPLITS["paired"]:
            path = tmp_path / label / f"reset-{i:02d}"
            info.update(reset_index=i, seed=1000 + i, initial_state_sha256=paired.STARTS[i])
            pose = np.zeros((len(BODIES), 7))
            pose[:, 3] = 1
            poses = [[k, *pose.ravel()] for k in range(INTERVAL + 1)]
            if label == "A" and i == 3:
                poses[7][8] = 0.02
            save_episode(
                path,
                poses=poses,
                actions=[(0, True, *([0.0] * 7))],
                settled=True,
                error=None,
                metadata=info,
            )
            (path / "report.json").write_text('{"verdict":"PASS"}')
    a, b = tmp_path / "A", tmp_path / "B"
    result = paired.compare(a, b)
    assert result["paired"]["improved"] == 1 and result["paired"]["regressed"] == 0
    assert result["counts"]["A"] == {
        "native_success": 20,
        "neighbor_violation": 1,
        "combined_pass": 19,
    }
    assert result["counts"]["B"]["combined_pass"] == 20
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = b / "reset-03" / "poses.parquet"
    table = pq.ParquetFile(path).read()
    table = table.set_column(1, table.schema[1], pa.array([0.001] * len(table)))
    pq.write_table(table, path)
    result = paired.compare(a, b)
    assert result["complete_pairs"] == 19 and "paired" not in result
    assert "settled poses differ" in result["incomplete"][0]["reason"]


def test_paired_limits_and_sign_test(paired):
    assert paired.lower(0, 20) == 0
    assert paired.lower(20, 20) == pytest.approx(0.0125 ** (1 / 20))
    assert paired.paired_stats([0] * 20)["two_sided_discordant_sign_p"] == 1
    a = paired.paired_stats([1] * 20)
    b = paired.paired_stats([-1] * 20)
    assert a["two_sided_discordant_sign_p"] == 2**-19
    assert a["pass_rate_difference_B_minus_A"] == 1
    assert a["conservative_95_interval"] == pytest.approx(
        [-x for x in reversed(b["conservative_95_interval"])]
    )


def expected_episode(record):
    expected = record.copy()
    for key in ("peak_neighbor_displacement_mm", "last_displacement_mm"):
        expected[key] = pytest.approx(record[key], abs=1e-10)
    if event := record.get("first_observed"):
        # Linux and macOS can round the same norm one float apart. Only the
        # measured value may vary. The step, rule, limit and verdict stay exact.
        value = event["value"]
        expected["first_observed"] = dict(
            event, value=pytest.approx(value, rel=0, abs=math.ulp(value))
        )
    return expected


def test_first_observation_rounding_only():
    record = json.loads((ROOT / "docs/measurements/libero-act-3.3.7.json").read_text())[
        "episodes"
    ][2]["A"]
    expected = expected_episode(record)
    event = record["first_observed"]
    linux = dict(event, value=0.010129545710399096)
    assert dict(record, first_observed=linux) == expected
    assert dict(record, first_observed=dict(linux, step=3133)) != expected
    assert dict(record, first_observed=dict(linux, limit=math.nextafter(0.01, 1))) != expected
    assert (
        dict(record, first_observed=dict(linux, value=math.nextafter(linux["value"], 0)))
        != expected
    )
    assert dict(record, verdict="PASS") != expected


@pytest.mark.parametrize("version", ["3.3.7", "3.17.0"])
@pytest.mark.parametrize("index", [3, 20])
@pytest.mark.parametrize("label", ["A", "B"])
def test_all_selected_episodes_against_measurements(paired, version, index, label):
    root = ROOT / "docs/measurements"
    path = ROOT / "examples/libero" / version / label / f"reset-{index:02d}"
    name = "libero-act-3.3.7.json" if version == "3.3.7" else "libero-act-pairs.json"
    summary = json.loads((root / name).read_text())
    identity, build, episode = paired.read_episode(path, index, label)
    row = summary["episodes"][index - 1]
    assert build["mujoco"] == version
    assert row["index"] == index and identity == (
        row["initial_state_sha256"],
        row["settled_poses_sha256"],
    )
    assert episode == expected_episode(row[label])
    assert episode["completion"] == Outcome.PASS
    assert (episode["constraint"] == Outcome.FAIL) == (
        label == "A" and (index == 3 or version == "3.3.7")
    )
    features = np.load(path / "inputs.npy", allow_pickle=False)
    assert features.shape == (episode["controls"], 19) and np.isfinite(features).all()

    import pyarrow.parquet as pq

    from faultline_robotics.libero import ACTIONS

    records = json.loads((root / "libero-action-replay.json").read_text())
    actions = pq.ParquetFile(path / "actions.parquet").read()
    inputs = np.column_stack([actions[col].to_numpy() for col in ACTIONS.names[2:]])[
        : records["controls"]
    ]
    fingerprint = hashlib.sha256(inputs.astype("<f8").tobytes()).hexdigest()
    runs = [
        r
        for r in records["experiments"]
        if r["reset"] == index and r["policy"] == label and r["recorded_on"] == version
    ]
    assert len(runs) == 2
    for replay in runs:
        assert replay["action_sha256"] == fingerprint
        assert replay["matches_recorded_poses"] == (replay["executed_on"] == version)
