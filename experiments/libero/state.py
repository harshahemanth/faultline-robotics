"""Generate demonstrations or evaluate a frozen, state-only ACT policy on LIBERO."""

import argparse
import hashlib
import json
import pickletools
import platform
import random
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import mujoco
import numpy as np
import robosuite
from design import LEROBOT_REV, LIBERO_REV, SPLITS, STARTS_HASH, TASK_HASH
from libero.libero import get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

from faultline_robotics.libero import BODIES, HORIZON, TASK, rescore, save_episode
from faultline_robotics.libero_monitor import Monitor


def task_files():
    task = Path(get_libero_path("bddl_files")) / "libero_object" / f"{TASK}.bddl"
    path = Path(get_libero_path("init_states")) / "libero_object" / f"{TASK}.pruned_init"
    if (
        hashlib.sha256(task.read_bytes()).hexdigest() != TASK_HASH
        or hashlib.sha256(path.read_bytes()).hexdigest() != STARTS_HASH
    ):
        raise ValueError("Unrecognized task definition or initial states")
    # Extract the one fixed float64 matrix without executing a pickle.
    with ZipFile(path) as archive:
        blobs = [
            arg.encode("latin1")
            for op, arg, _ in pickletools.genops(archive.read("archive/data.pkl"))
            if op.name == "BINUNICODE" and len(arg) == 50 * 110 * 8
        ]
    if len(blobs) != 1:
        raise ValueError("Expected one 50 x 110 initial-state matrix")
    return task, np.frombuffer(blobs[0], dtype="<f8").reshape(50, 110).copy()


class Steps:
    """Adapt the camera-free control environment to the monitor's step interface."""

    def __init__(self, env):
        self.env = env

    def step(self, action):
        obs, reward, done, _ = self.env.step(action)
        return obs, reward, done, False, {"is_success": self.env.check_success()}


class Demonstrator:
    def __init__(self, height):
        self.height = height
        self.metadata = {"policy": "waypoint teacher", "carry_height_m": height}

    def reset(self):
        self.plan = None

    def __call__(self, features, i):
        hand = features[:3]
        if self.plan is None:
            x, y = features[10:12]
            u, v = (hand + features[-3:])[:2]
            self.plan = [
                (30, x, y, 0.16, -1),
                (60, x, y, 0.04, -1),
                (76, x, y, 0.04, 1),
                (111, x, y, self.height, 1),
                (176, u, v, self.height, 1),
                (191, u, v, 0.15, 1),
                (HORIZON, u, v, 0.15, -1),
            ]
        for end, x, y, z, grip in self.plan:
            if i < end:
                delta = np.clip((np.array([x, y, z]) - hand) * 18, -0.8, 0.8)
                return np.r_[delta, 0.0, 0.0, 0.0, grip]
        raise ValueError("Control outside the demonstration horizon")


def features(obs, domain, i):
    hand = obs["robot0_eef_pos"]
    centers = domain.sim.data.body_xpos
    target = centers[domain.obj_body_id[BODIES[0]]]
    basket = centers[domain.obj_body_id["basket_1"]]
    return np.r_[
        hand,
        obs["robot0_eef_quat"],
        obs["robot0_gripper_qpos"],
        i / HORIZON,
        target,
        target - hand,
        basket - hand,
    ]


@contextmanager
def environment(seed, task, state):
    random.seed(seed)
    np.random.seed(seed)
    env = ControlEnv(
        bddl_file_name=str(task),
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        control_freq=20,
    )
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(state)
        for robot in env.robots:
            robot.controller.use_delta = True
        yield env
    finally:
        env.close()


def rollout(policy, index, state, task, output, split):
    start_hash = hashlib.sha256(state.tobytes()).hexdigest()
    if split != "train" and start_hash in policy.metadata.get("train_initial_states", ()):
        raise ValueError("Held-out start appears in the training set")
    seed = 1000 + index
    policy.reset()
    with environment(seed, task, state) as env:
        wrapper = Steps(env)
        monitor = Monitor(env.env)
        metadata = {
            **policy.metadata,
            "split": split,
            "reset_index": index,
            "seed": seed,
            "initial_state_sha256": start_hash,
            "libero_source": LIBERO_REV,
            "lerobot_source": LEROBOT_REV,
            "bddl_sha256": TASK_HASH,
            "starts_sha256": STARTS_HASH,
            "action_mode": "relative",
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        inputs, actions = [], []
        error, settled = None, False
        try:
            with monitor.attached():
                for _ in range(10):
                    obs, success, done = monitor.advance(
                        wrapper, np.array([0.0, 0, 0, 0, 0, 0, -1])
                    )
                    if success or done:
                        raise ValueError("Task ended during settling")
                settled = monitor.baseline()
                metadata["quiet_steps"] = monitor.quiet
                for i in range(HORIZON):
                    f = features(obs, env.env, i)
                    if f.shape != (19,) or not np.isfinite(f).all():
                        raise ValueError("Bad policy observation")
                    action = np.asarray(policy(f, i), dtype=np.float64)
                    if (
                        action.shape != (7,)
                        or not np.isfinite(action).all()
                        or (abs(action) > 1).any()
                    ):
                        raise ValueError("Bad policy action")
                    obs, success, done = monitor.advance(wrapper, action.copy())
                    inputs.append(f)
                    actions.append((i, success, *action))
                    if success or done:
                        break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            save_episode(
                output,
                poses=monitor.poses,
                actions=actions,
                settled=settled,
                error=error,
                metadata=metadata,
            )
            np.save(output / "inputs.npy", np.asarray(inputs), allow_pickle=False)
            report = rescore(output)
            data = {"index": index, "verdict": report.verdict, **asdict(report)}
            (output / "report.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
            print(json.dumps(data, allow_nan=False), flush=True)


def run(policy, split, output):
    task, states = task_files()
    output.mkdir(parents=True, exist_ok=False)
    for index in SPLITS[split]:
        rollout(policy, index, states[index], task, output / f"reset-{index:02d}", split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--teacher-height", type=float)
    group.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.teacher_height is not None:
        if args.split not in ("train", "dev"):
            parser.error("Teacher episodes are restricted to training and development")
        policy = Demonstrator(args.teacher_height)
    else:
        from act import Actor

        policy = Actor(args.checkpoint)
    run(policy, args.split, args.output)


if __name__ == "__main__":
    main()
