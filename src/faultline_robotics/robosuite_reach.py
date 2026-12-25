"""Compare two Panda reaches in the native robosuite physics loop."""

import argparse
from pathlib import Path

import numpy as np

from faultline_robotics import MotionLimit, RobosuiteRecorder, Task, compare, save_report
from faultline_robotics.panda import make_panda, panda_gripper

SEED = 7
SETTLE = 12
ACTIONS = 80
TASK = Task(
    steps=1 + ACTIONS * 25,
    control_interval=25,  # 20 Hz actions at a 2 ms physics step
    completion_id="reach-130mm-above-initial-cube-within-10mm-v1",
    hold_steps=50,
    protected=(MotionLimit("cube_main", max_displacement=0.010),),
)


def make_env(*, lite_physics=None):
    return make_panda("Lift", horizon=SETTLE + ACTIONS, seed=SEED, lite_physics=lite_physics)


def prepare(env):
    if not hasattr(env, "seed"):
        np.random.seed(SEED)  # robosuite 1.4 uses the global generator.
    observation = env.reset()
    quiet = 0
    for _ in range(SETTLE):
        observation, _, _, _ = env.step(np.array([0.0, 0, 0, 0, 0, 0, 1]))
        # Check the last three control ticks in this fixed scene.
        quiet = quiet + 1 if np.max(np.abs(env.sim.data.qvel)) < 0.01 else 0
    return observation, quiet >= 3


def record(env, route: str, output: Path):
    observation, settled = prepare(env)
    cube = observation["cube_pos"].copy()
    goal = cube + [0, 0, 0.13]
    eef = panda_gripper(env).correct_naming("eef")
    height = 0.012 if route == "low" else 0.09
    waypoints = [
        cube + [0, -0.09, 0.09],
        cube + [0, -0.09, height],
        cube + [0, 0.075, height],
        goal,
    ]

    def at_goal(data):
        return np.linalg.norm(data.body(eef).xpos - goal) <= 0.010

    recording = RobosuiteRecorder(
        env, TASK, completed=at_goal, policy_id=route, seed=SEED, settled=settled
    )
    for i in range(ACTIONS):
        delta = waypoints[min(i // 18, 3)] - observation["robot0_eef_pos"]
        action = np.r_[np.clip(12 * delta, -1, 1), 0, 0, 0, 1]
        observation, _, done, _ = recording.step(action)
        if done:
            break
    return recording.save(output)


def run(output: Path) -> int:
    if output.exists():
        raise FileExistsError(output)
    for route in ("high", "low"):
        env = make_env()
        try:
            report = record(env, route, output / route)
        finally:
            env.close()
        print(f"{route}  |  Reach {report.completion}  |  Cube motion {report.constraint}")
        if event := report.first_observed:
            print(f"  cube_main crossed {event.rule} at physics step {event.step}")
        for issue in report.issues:
            print(f"  {issue}")
    result = compare(output / "high", output / "low")
    save_report(result, output / "report")
    print(f"Gate {result['verdict']}  |  Open {output / 'report/index.html'}")
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[result["verdict"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for both runs and the report")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new output directory.")
    try:
        return run(args.output)
    except ImportError as error:
        parser.error(f"Use robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7 ({error}).")
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
