"""Place a can while protecting three other objects in robosuite PickPlace."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from faultline_robotics import MotionLimit, RobosuiteRecorder, Task, compare, save_report
from faultline_robotics.panda import make_panda, panda_gripper
from faultline_robotics.webview import standalone

# Different placement generators. Each layout puts milk in the shortcut's path.
SEED_14 = 7
SEED_15 = 720
SETTLE = 24
ACTIONS = 265
# Commanded transfer heights in metres. Each route gets a fresh controller and reset.
HEIGHTS = {"baseline": 1.095, "shortcut": 0.995, "adjusted": 1.040}
TASK = Task(
    steps=1 + ACTIONS * 25,  # 20 Hz control, 500 Hz physics, including step zero
    dt=0.002,
    control_interval=25,
    completion_id="can-in-bin3-and-gripper-clear-100mm-v1",
    hold_steps=50,
    protected=(
        MotionLimit("Milk_main", max_displacement=0.010, max_rotation=0.20),
        MotionLimit("Bread_main", max_displacement=0.005, max_rotation=0.20),
        MotionLimit("Cereal_main", max_displacement=0.005, max_rotation=0.20),
    ),
)


def make_env():
    import robosuite

    seed = SEED_14 if robosuite.__version__.startswith("1.4.") else SEED_15
    return make_panda("PickPlace", horizon=SETTLE + ACTIONS, seed=seed)


def still_enough(samples) -> bool:
    """Check pose drift during the last 300 ms of the hold, before the first action."""
    if len(samples) != 7:
        return False
    times, objects, robot = map(np.asarray, zip(*samples, strict=True))
    if times.shape != (7,) or objects.shape != (7, 4, 7) or robot.shape != (7, 9):
        return False
    if not all(np.isfinite(values).all() for values in (times, objects, robot)):
        return False
    if not np.allclose(np.diff(times), 0.05, atol=1e-9, rtol=0):
        return False
    position, quat = objects[:, :, :3], objects[:, :, 3:]
    if not np.allclose(np.linalg.norm(quat, axis=2), 1, atol=1e-6, rtol=0):
        return False
    distance = np.linalg.norm(position - position[0], axis=2)
    dots = np.abs(np.sum(quat * quat[0], axis=2))  # q and -q describe the same pose
    angle = 2 * np.arccos(np.clip(dots, 0.0, 1.0))
    drift = np.abs(robot - robot[0])
    # These tolerances are for this setup. Scoring uses the independent limits in TASK.
    return bool(
        distance.max() < 0.0005
        and angle.max() < 0.01
        and drift[:, :7].max() < 0.001  # arm joints, radians
        and drift[:, 7:].max() < 0.001  # finger joints, metres
    )


def settle_pickplace(env):
    objects = ("Milk_joint0", "Bread_joint0", "Cereal_joint0", "Can_joint0")
    arm = tuple(f"robot0_joint{i}" for i in range(1, 8))
    fingers = tuple(panda_gripper(env).joints)
    window: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=7)
    for _ in range(SETTLE):
        obs, _, done, _ = env.step(np.array([0.0, 0, 0, 0, 0, 0, 1]))
        data = env.sim.data._data
        if done or data.warning.number.any():
            return obs, False
        poses = np.stack([data.joint(name).qpos for name in objects])
        joints = np.concatenate([data.joint(name).qpos for name in arm + fingers])
        window.append((float(data.time), poses, joints))
    return obs, still_enough(window)


def waypoints(can, height):
    """End tick, world position and gripper command. Only the transfer height changes."""
    grasp = can + [0, 0, 0.021]
    transit = np.array([0.15, 0.345, 1.075])
    place = np.array([0.15, 0.345, 0.91])
    return [
        (22, grasp + [0, 0, 0.214], -1),
        (51, grasp, -1),
        (68, grasp, 1),
        (90, np.r_[can[:2], height], 1),
        (110, np.array([0.143, -0.105, height]), 1),
        (186, transit, 1),
        (209, place, 1),
        (222, place, -1),
        (246, transit, -1),
        (ACTIONS, np.array([-0.06, -0.1, 1.05]), 1),
    ]


def record(env, route: str, output: Path):
    seed = getattr(env, "seed", SEED_14)
    if not hasattr(env, "seed"):
        np.random.seed(seed)  # robosuite 1.4 uses the global generator.
    env.reset()
    obs, settled = settle_pickplace(env)
    eef = panda_gripper(env).correct_naming("eef")

    def completed(data):
        # This task only asks for the can. Change completion_id if you change the rule.
        can = data.body("Can_main").xpos
        distance = np.linalg.norm(data.body(eef).xpos - can)
        return not env.not_in_bin(can, 3) and distance > 0.1

    recording = RobosuiteRecorder(
        env, TASK, completed=completed, policy_id=route, seed=seed, settled=settled
    )
    if settled:
        plan = waypoints(obs["Can_pos"].copy(), HEIGHTS[route])
        for tick in range(ACTIONS):
            _, target, grip = next(phase for phase in plan if tick < phase[0])
            delta = target - obs["robot0_eef_pos"]
            action = np.r_[np.clip(10 * delta, -0.6, 0.6), 0, 0, 0, grip]
            obs, _, done, _ = recording.step(action)
            if done:
                break
    return recording.save(output)


def run(output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory.")
    for route in HEIGHTS:
        env = make_env()
        try:
            if route == "baseline":
                seed = getattr(env, "seed", SEED_14)
                output.mkdir(parents=True, exist_ok=False)
            report = record(env, route, output / route)
        finally:
            env.close()
        print(f"{route}  |  Can placement {report.completion}  |  Motion {report.constraint}")
        for issue in report.issues:
            print(f"  {issue}")

    regression = compare(output / "baseline", output / "shortcut")
    fix = compare(output / "shortcut", output / "adjusted")
    for result, folder in ((regression, "regression"), (fix, "report")):
        save_report(result, output / folder)
        labels = result["labels"]
        print(f"{labels['baseline']} to {labels['candidate']}  |  Gate {result['verdict']}")
    page = standalone(
        regression,
        example={
            "mode": f"Panda · robosuite PickPlace · Seed {seed}",
            "title": "Can the Panda place the can without disturbing the groceries?",
            "description": "Compare the low transfer with the baseline, then check a fresh "
            "run with a higher path. Select an object below to see when it moved.",
            "choices": ["Low transfer", "Higher transfer"],
            "alternative": fix,
        },
    )
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Open {output / 'index.html'} to switch between comparisons.")
    if "INSUFFICIENT_DATA" in (regression["verdict"], fix["verdict"]):
        return 2
    case = regression["cases"][0]
    if not (
        case["baseline"]["verdict"] == "PASS"
        and case["candidate"]["completion"] == "PASS"
        and case["candidate"]["constraint"] == "FAIL"
        and fix["verdict"] == "PASS"
    ):
        print("The expected motion failure and passing fix were not reproduced.")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for recordings and reports")
    args = parser.parse_args()
    try:
        return run(args.output)
    except ImportError as error:
        parser.error(f"Use robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7 ({error}).")
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
