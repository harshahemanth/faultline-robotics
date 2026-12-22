"""Train a small CPU LeRobot ACT and serve predictions from a frozen checkpoint."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from design import SPLITS
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act import ACTConfig, ACTPolicy
from safetensors.torch import load_file, save_file

from faultline_robotics import LeRobotPolicy
from faultline_robotics.libero import ACTIONS, rescore
from faultline_robotics.scoring import Outcome

CHUNK = 8
EXECUTE = 4
SEED = 2026
TRAIN = SPLITS["train"]


def make_policy():
    config = ACTConfig(
        device="cpu",
        push_to_hub=False,
        chunk_size=CHUNK,
        n_action_steps=EXECUTE,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (10,)),
            "observation.environment_state": PolicyFeature(FeatureType.ENV, (9,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        dim_model=64,
        n_heads=4,
        dim_feedforward=192,
        n_encoder_layers=2,
        n_decoder_layers=1,
        use_vae=False,
        dropout=0.0,
        pretrained_backbone_weights=None,
    )
    return ACTPolicy(config)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples(root):
    """Include every complete demonstration, even if a neighbor moved."""
    xs, actions, lengths, starts = [], [], [], []
    heights = set()
    for i in TRAIN:
        episode = root / f"reset-{i:02d}"
        info = json.loads((episode / "libero.json").read_text())["run"]
        report = rescore(episode)
        if (
            info["split"] != "train"
            or info["reset_index"] != i
            or info["policy"] != "waypoint teacher"
            or report.issues
            or report.completion != Outcome.PASS
        ):
            raise ValueError(f"Invalid training episode {i}")
        heights.add(info["carry_height_m"])
        starts.append(info["initial_state_sha256"])
        x = np.load(episode / "inputs.npy", allow_pickle=False)
        if x.shape != (report.controls, 19) or not np.isfinite(x).all():
            raise ValueError(f"Invalid features at reset {i}")
        table = pq.ParquetFile(episode / "actions.parquet").read()
        y = np.column_stack([table[key].to_numpy() for key in ACTIONS.names[2:]])
        xs.append(x)
        actions.append(y)
        lengths.append(len(x))
    if len(heights) != 1 or len(set(starts)) != len(TRAIN):
        raise ValueError("Need one teacher and distinct initial states")
    x = torch.tensor(np.concatenate(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate(actions), dtype=torch.float32)
    stats = {
        "x_mean": x.mean(0),
        "x_std": x.std(0).clamp_min(0.015),
        "y_mean": y.mean(0),
        "y_std": y.std(0),
    }
    x = (x - stats["x_mean"]) / stats["x_std"]
    y = (y - stats["y_mean"]) / stats["y_std"].clamp_min(1e-6)
    # Pad each episode separately. A chunk can never include another reset.
    row = torch.arange(len(x))[:, None] + torch.arange(CHUNK)
    end = torch.tensor(np.repeat(np.cumsum(lengths), lengths))[:, None]
    data = {
        "observation.state": x[:, :10],
        "observation.environment_state": x[:, 10:],
        "action": y[torch.minimum(row, end - 1)],
        "action_is_pad": row >= end,
    }
    return (
        data,
        stats,
        {
            "train_indices": TRAIN,
            "train_initial_states": starts,
            "train_controls": len(x),
            "teacher_height_m": heights.pop(),
        },
    )


def train(root, output, updates):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    data, stats, info = examples(root)
    policy = make_policy().train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=0.00005)
    output.mkdir(parents=True, exist_ok=False)
    for step in range(1, updates + 1):
        indices = torch.randint(info["train_controls"], (64,))
        batch = {key: value[indices] for key, value in data.items()}
        loss, _ = policy(batch)
        if not torch.isfinite(loss):
            raise ValueError("ACT produced non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 250 == 0 or step == updates:
            print(f"{step} updates, batch L1 {loss.item():.6f}", flush=True)
    weights = output / "model.safetensors"
    save_file({**policy.state_dict(), **stats}, weights)
    info.update(
        {
            "policy": "LeRobot ACT (simulator state)",
            "weights_sha256": digest(weights),
            "seed_train": SEED,
            "updates": updates,
            "chunk": CHUNK,
            "execute": EXECUTE,
            "parameters": sum(p.numel() for p in policy.parameters()),
            "torch": torch.__version__,
            "python_train": platform.python_version(),
        }
    )
    (output / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {info['parameters']} parameters, SHA-256 {info['weights_sha256']}")


class Actor:
    def __init__(self, checkpoint):
        torch.set_num_threads(2)
        self.metadata = json.loads((checkpoint / "model.json").read_text())
        weights = checkpoint / "model.safetensors"
        if (
            digest(weights) != self.metadata["weights_sha256"]
            or self.metadata["chunk"] != CHUNK
            or self.metadata["execute"] != EXECUTE
        ):
            raise ValueError("Incompatible ACT checkpoint")
        self.policy = make_policy().eval()
        state = load_file(weights)
        self.x_mean, self.x_std = state.pop("x_mean"), state.pop("x_std")
        self.y_mean, self.y_std = state.pop("y_mean"), state.pop("y_std")
        self.policy.load_state_dict(state, strict=True)
        self.agent = LeRobotPolicy(
            self.policy, preprocess=self._observation, postprocess=self._action
        )

    def reset(self):
        self.agent.reset()

    def _observation(self, features):
        x = (torch.tensor(features, dtype=torch.float32) - self.x_mean) / self.x_std
        return {
            "observation.state": x[None, :10],
            "observation.environment_state": x[None, 10:],
        }

    def _action(self, y):
        return (y[0] * self.y_std + self.y_mean).clamp(-1, 1).numpy()

    @torch.inference_mode()
    def __call__(self, features, i):
        return self.agent(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=1500)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("Need at least one update")
    train(args.demonstrations, args.output, args.updates)
