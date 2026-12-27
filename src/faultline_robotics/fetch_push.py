"""Compare two pushes of the same block in Gymnasium Robotics FetchPush-v4."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from faultline_robotics import GymnasiumRecorder, Task, compare, max_contact_force, save_report

# A scripted test case. The limit was chosen to illustrate a regression in
# simulation. Choose your own threshold and starts for a real evaluation.
SEED = 4
TOTAL_FORCE = max_contact_force("robot0:gripper_link", "object0", newtons=800)
SINGLE_CONTACT = max_contact_force(
    "robot0:gripper_link", "object0", newtons=800, aggregation="max"
)


def start(env):
    """Allow five stationary actions, checking the block and arm before capture."""
    obs, _ = env.reset(seed=SEED)
    stable = 0
    for _ in range(5):
        previous_hand = obs["observation"][:3].copy()
        obs, _, _, _, _ = env.step(np.zeros(4))
        data = env.unwrapped.data
        # Block speed below 1 mm/s and hand drift below 0.25 mm per action.
        slow_block = np.linalg.norm(data.joint("object0:joint").qvel[:3]) < 0.001
        steady_hand = np.linalg.norm(obs["observation"][:3] - previous_hand) < 0.00025
        stable = stable + 1 if slow_block and steady_hand else 0
    return obs, stable >= 2


def actions(obs, push_speed):
    """Lift the gripper, line up behind the block, lower it, then push."""
    block, goal = obs["achieved_goal"], obs["desired_goal"]
    direction = goal - block
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    behind, end = block - 0.085 * direction, goal - 0.045 * direction

    def action(step, observation):
        hand = observation["observation"][:3]
        if step < 4:
            target = np.r_[hand[:2], 0.56]
        elif step < 14:
            target = np.r_[behind[:2], 0.56]
        elif step < 21:
            target = behind
        else:
            target = end
        speed = 1.0 if step < 21 else push_speed
        return np.r_[np.clip((target - hand) * 20, -speed, speed), 0].astype(np.float32)

    return action


def record(output, policy, push_speed):
    import gymnasium as gym
    import gymnasium_robotics

    gym.register_envs(gymnasium_robotics)
    with gym.make("FetchPush-v4") as env:
        obs, settled = start(env)
        base: Any = env.unwrapped
        goal = obs["desired_goal"].copy()
        limit = base.distance_threshold
        # Five warm-up actions leave 45 actions in the standard 50-action episode.
        task = Task(
            steps=1 + 45 * base.n_substeps,
            dt=float(base.model.opt.timestep),
            control_interval=base.n_substeps,
            completion_id=f"FetchPush-v4 · Block within {limit * 100:g} cm of goal · v1",
            rules=(TOTAL_FORCE, SINGLE_CONTACT),
        )
        recorder = GymnasiumRecorder(
            env,
            task,
            completed=lambda data: np.linalg.norm(data.site("object0").xpos - goal) < limit,
            policy_id=policy,
            seed=SEED,
            settled=settled,
        )
        action = actions(obs, push_speed)
        for step in range(45):
            obs, _, terminated, truncated, _ = recorder.step(action(step, obs))
            if terminated or truncated:
                break
        return recorder.save(output / policy)


def run(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    for name, speed in (("gentle", 0.25), ("fast", 1.0)):
        report = record(output, name, speed)
        print(f"{name}  |  Task {report.completion}  |  Force {report.constraint}")
        checks = {check.name: check for check in report.checks}
        for label, rule in (("Sum", TOTAL_FORCE), ("Largest contact", SINGLE_CONTACT)):
            force = checks.get(rule.name)
            if force is None or force.peak is None:
                print(f"  {label}  |  Peak unknown")
            else:
                print(
                    f"  {label} {force.outcome}  |  Peak {force.peak:.1f} N at step {force.peak_step}"
                )
    change = compare(output / "gentle", output / "fast")
    save_report(change, output / "report")
    print(f"Comparison {change['verdict']}  |  Open {output / 'report/index.html'}")
    if change["verdict"] == "INSUFFICIENT_DATA":
        return 2
    case = change["cases"][0]
    # Both pushes reach the goal. Only the summed load should block the fast one.
    failed = {
        check["name"] for check in case["candidate"]["checks"] if check["outcome"] == "FAIL"
    }
    return (
        0
        if (
            case["baseline"]["verdict"] == case["candidate"]["completion"] == "PASS"
            and failed == {TOTAL_FORCE.name}
        )
        else 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new folder for recordings and report")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.output))
    except FileExistsError:
        parser.error("Choose a new output directory")
    except ImportError as error:
        parser.error(f"{error}. Install the fetch extra in this environment.")
