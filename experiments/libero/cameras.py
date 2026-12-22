"""Reset-zero diagnostic. Change both image orientations and nothing else."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from artifacts import ASSETS_REV, BACKBONE_REV, POLICY, POLICY_REV, WEIGHTS_SHA

from faultline_robotics.libero import HORIZON, POSES, TASK, rescore

CAMS = ("observation.images.image", "observation.images.image2")
CONDITIONS = ("canonical", "extra_180")
START = json.loads(Path(__file__).with_name("starts.json").read_text())[0]


def present(obs, condition):
    """Rotate the two canonical views together without changing state or camera order."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown camera condition {condition}")
    state = obs["observation.state"]
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite eight-element robot state")
    result = dict(obs)
    for name in CAMS:
        rgb = obs[name]
        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or np.ptp(rgb) == 0:
            raise ValueError(f"Invalid camera frame for {name}")
        if condition == "extra_180":
            result[name] = np.ascontiguousarray(rgb[::-1, ::-1])
    return result


def fingerprint(obs):
    """Bind the initial robot state and both unmodified canonical images in order."""
    digest = hashlib.sha256(obs["observation.state"].astype("<f4").tobytes())
    for name in CAMS:
        digest.update(obs[name].tobytes())
    return digest.hexdigest()


def check_pair(root):
    """Reject a partial or unmatched diagnostic before displaying the two outcomes."""
    from PIL import Image

    identity = None
    summary = {}
    for condition in CONDITIONS:
        case = root / condition / "reset-00"
        path = case / "episode"
        report = rescore(path)
        if report.issues:
            raise ValueError(f"Incomplete {condition} episode: {report.issues}")
        info = json.loads((path / "libero.json").read_text())["run"]
        expected = {
            "camera_condition": condition,
            "policy": POLICY,
            "revision": POLICY_REV,
            "backbone_revision": BACKBONE_REV,
            "assets_revision": ASSETS_REV,
            "weights_sha256": WEIGHTS_SHA,
            "initial_state_sha256": START,
            "instruction": TASK.replace("_", " "),
            "seed": 1000,
            "reset_index": 0,
            "action_mode": "relative",
            "requested_controls": HORIZON,
            "n_action_steps": 10,
            "device": "cpu",
        }
        if (
            any(type(info.get(k)) is not type(v) or info[k] != v for k, v in expected.items())
            or type(info.get("quiet_steps")) is not int
            or info["quiet_steps"] < 25
            or not info.get("platform")
            or not isinstance(info.get("versions"), dict)
            or info["versions"].get("mujoco") != "3.3.7"
            or info["versions"].get("lerobot") != "0.7.1"
        ):
            raise ValueError(f"Unexpected {condition} configuration or start")
        first = {"observation.state": np.asarray(info["initial_robot_state"], dtype="<f4")}
        for i, name in enumerate(CAMS, 1):
            with Image.open(case / f"camera{i}.png") as image:
                first[name] = np.asarray(image)
        # A second half-turn undoes the intended perturbation for comparison.
        observed = fingerprint(present(first, condition))
        if observed != info["initial_observation_sha256"]:
            raise ValueError(f"Unexpected {condition} camera inputs")
        batch = next(pq.ParquetFile(path / "poses.parquet").iter_batches(batch_size=1))
        baseline = tuple(batch.column(k)[0].as_py() for k in range(1, len(POSES)))
        key = (observed, baseline, info["platform"], info["versions"])
        if identity is not None and identity != key:
            raise ValueError("Camera pair has different initial observations, poses or builds")
        identity = key
        summary[condition] = {
            "completion": report.completion,
            "constraint": report.constraint,
            "verdict": report.verdict,
            "controls": report.controls,
        }
    return summary
