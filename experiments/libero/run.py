"""Run one public SmolVLA checkpoint on one fixed LIBERO-Object task."""

import argparse
import hashlib
import json
import platform
import random
import resource
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from artifacts import (
    ASSETS_REV,
    BACKBONE_DIR,
    BACKBONE_REV,
    POLICY,
    POLICY_DIR,
    POLICY_REV,
    WEIGHTS_SHA,
    verify_weights,
)
from cameras import CAMS, CONDITIONS, check_pair, fingerprint, present
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla import SmolVLAPolicy
from observations import archive
from PIL import Image

from faultline_robotics.libero import HORIZON, TASK, rescore, save_episode

OUTPUT = Path("/output")


def load_policy():
    verify_weights()
    config = PreTrainedConfig.from_pretrained(POLICY_DIR, local_files_only=True)
    config.device = "cpu"
    config.vlm_model_name = str(BACKBONE_DIR)
    # Skip duplicate initialization from the base VLM. Require every parameter
    # from the LIBERO checkpoint, including the entire vision-language encoder.
    config.load_vlm_weights = False
    policy = (
        SmolVLAPolicy.from_pretrained(POLICY_DIR, config=config, strict=True).float().eval()
    )
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=POLICY_DIR,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": str(BACKBONE_DIR)},
        },
    )
    return policy, pre, post


def select(model, obs, task, first_dir):
    policy, pre, post = model
    inputs = {"observation.state": torch.from_numpy(obs["observation.state"]), "task": task}
    for index, name in enumerate(CAMS, 1):
        rgb = obs[name]
        if first_dir is not None:
            Image.fromarray(rgb).save(first_dir / f"camera{index}.png")
        inputs[name] = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255)
    batch = pre(inputs)
    for index in (1, 2):
        camera = batch[f"observation.images.camera{index}"]
        if camera.shape != (1, 3, 256, 256) or not torch.equal(
            camera[0], inputs[CAMS[index - 1]]
        ):
            raise ValueError("Checkpoint camera mapping disagrees with the environment")
    action = post(policy.select_action(batch))
    if action.shape != (1, 7) or not torch.isfinite(action).all():
        raise ValueError("Invalid seven-dimensional action")
    return action[0].cpu().numpy().copy()


def capture(directory, i, obs):
    """Preserve the simulator views before perturbation, including the terminal frame."""
    rgb = np.concatenate([obs[name] for name in CAMS], axis=1)
    Image.fromarray(rgb).save(directory / f"{i:03d}.png", compress_level=1)
    with (directory / "states.jsonl").open("a") as file:
        row = {"step": i, "state": obs["observation.state"].tolist()}
        file.write(json.dumps(row, allow_nan=False) + "\n")


@torch.inference_mode()
def run_episode(model, index, controls, output, *, condition="canonical", record=False):
    from lerobot.sim.integrations.libero import (
        LiberoEnv,
        canonical_observation,
        get_libero_dummy_action,
    )
    from libero.libero import benchmark
    from state import task_files

    from faultline_robotics.libero_monitor import Monitor

    seed = 1000 + index
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for component in model:
        component.reset()
    output.mkdir()
    if record:
        (output / "frames").mkdir()
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    if suite.get_task(0).name != TASK:
        raise ValueError("Unexpected LIBERO task order")
    # Validate the pinned assets before the integration deserializes the reset file.
    _, expected_starts = task_files()
    env = LiberoEnv(
        suite,
        0,
        "libero_object",
        episode_index=index,
        obs_type="pixels_agent_pos",
        observation_height=256,
        observation_width=256,
        control_mode="relative",
        control_freq=20,
        num_steps_wait=0,
        hard_reset=True,
    )
    start = perf_counter()
    try:
        if not np.array_equal(expected_starts, env._init_states):
            raise ValueError("LeRobot loaded different initial states")
        # Perform the usual ten no-ops explicitly so the monitor can verify settling.
        env.reset(seed=seed)
        monitor = Monitor(env._env.env)
        info = {
            "policy": POLICY,
            "revision": POLICY_REV,
            "weights_sha256": WEIGHTS_SHA,
            "backbone_revision": BACKBONE_REV,
            "assets_revision": ASSETS_REV,
            "instruction": env.task_description,
            "camera_condition": condition,
            "seed": seed,
            "reset_index": index,
            "initial_state_sha256": hashlib.sha256(
                env._init_states[index].tobytes()
            ).hexdigest(),
            "action_mode": "relative",
            "device": "cpu",
            "n_action_steps": model[0].config.n_action_steps,
            "versions": {
                k: version(k)
                for k in (
                    "lerobot",
                    "torch",
                    "hf-libero",
                    "robosuite",
                    "mujoco",
                    "transformers",
                    "numpy",
                    "pyarrow",
                )
            },
            "platform": platform.platform(),
            "requested_controls": controls,
        }
        actions = []
        settled = False
        error = None
        try:
            with monitor.attached():
                for _ in range(10):
                    obs, success, done = monitor.advance(
                        env, np.array(get_libero_dummy_action(), dtype=np.float32)
                    )
                    if success or done:
                        raise ValueError("Task ended during settling")
                settled = monitor.baseline()
                info["quiet_steps"] = monitor.quiet
                print(f"Initial state {index} settled={settled}, quiet steps={monitor.quiet}")
                torch.manual_seed(seed)
                for i in range(controls):
                    original = canonical_observation(obs)
                    inputs = present(original, condition)
                    if i == 0:
                        info["initial_robot_state"] = original["observation.state"].tolist()
                        info["initial_observation_sha256"] = fingerprint(original)
                    if record:
                        capture(output / "frames", i, original)
                    action = select(
                        model, inputs, env.task_description, output if i == 0 else None
                    )
                    obs, success, done = monitor.advance(env, action.copy())
                    actions.append((i, success, *action))
                    if i == 0 or (i + 1) % 20 == 0 or done:
                        print(
                            f"Control {i + 1}, physics samples {len(monitor.poses)}, success={success}"
                        )
                    if done or success:
                        break
                if record:
                    capture(output / "frames", len(actions), canonical_observation(obs))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            info["elapsed_seconds"] = perf_counter() - start
            info["peak_process_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            save_episode(
                output / "episode",
                poses=monitor.poses,
                actions=actions,
                settled=settled,
                error=error,
                metadata=info,
            )
            report = rescore(output / "episode")
            result = {"verdict": report.verdict, **asdict(report)}
            (output / "report.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            print(json.dumps(result, allow_nan=False))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, choices=range(50))
    parser.add_argument("--controls", type=int, default=HORIZON)
    parser.add_argument(
        "--camera-pair",
        action="store_true",
        help="Compare the canonical views with an extra 180-degree rotation on reset 0",
    )
    args = parser.parse_args()
    if not 1 <= args.controls <= HORIZON:
        parser.error(f"controls must be between 1 and {HORIZON}")
    if args.camera_pair and (args.index != 0 or args.controls != HORIZON):
        parser.error("--camera-pair requires reset 0 and the full horizon")
    print(f"Loading {POLICY} from {POLICY_REV} on CPU")
    model = load_policy()
    if args.camera_pair:
        for condition in CONDITIONS:
            print(f"Camera condition: {condition}")
            directory = OUTPUT / condition
            directory.mkdir()
            run_episode(
                model, 0, HORIZON, directory / "reset-00", condition=condition, record=True
            )
        result = check_pair(OUTPUT)
        for condition in CONDITIONS:
            archive(OUTPUT / condition / "reset-00")
        with (OUTPUT / "camera-pair.json").open("x") as file:
            file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Verified one matched camera diagnostic on reset 0.")
        print(json.dumps(result))
        return
    run_episode(model, args.index, args.controls, OUTPUT / f"reset-{args.index:02d}")


if __name__ == "__main__":
    main()
