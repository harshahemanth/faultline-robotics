"""Recompute the commands from each stored camera decision without stepping a simulator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from cameras import CONDITIONS, check_pair
from observations import CHUNK, decisions

from faultline_robotics.libero import ACTIONS


def check_predictions(case, model):
    import torch
    from run import select

    if model[0].config.n_obs_steps != 1 or model[0].config.n_action_steps != CHUNK:
        raise ValueError("Expected one observation and ten commands per prediction")
    episode = case / "episode"
    info = json.loads((episode / "libero.json").read_text())["run"]
    actions = pq.ParquetFile(episode / "actions.parquet").read()
    expected = np.column_stack([actions[k].to_numpy() for k in ACTIONS.names[2:]])
    for component in model:
        component.reset()
    torch.manual_seed(info["seed"])
    predicted = []
    with torch.inference_mode():
        for _, count, obs in decisions(case):
            # SmolVLA only runs inference on an empty action queue. Reusing this
            # input for queued calls lets us verify exactly what was executed.
            for _ in range(count):
                predicted.append(select(model, obs, info["instruction"], None))
    actual = np.stack(predicted)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Incomplete or invalid action predictions")
    with (case / "decisions.parquet").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {
        "inputs_sha256": digest,
        "decisions": (len(expected) + CHUNK - 1) // CHUNK,
        "controls": len(expected),
        "exact_controls": int(np.count_nonzero((actual == expected).all(axis=1))),
        "max_abs_difference": float(np.max(np.abs(actual - expected))),
    }


def verify(root):
    import platform

    import torch
    import transformers
    from run import load_policy

    check_pair(root)
    model = load_policy()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "threads": torch.get_num_threads(),
        "conditions": {
            key: check_predictions(root / key / "reset-00", model) for key in CONDITIONS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
