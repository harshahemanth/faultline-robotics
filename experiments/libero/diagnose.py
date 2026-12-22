"""Compare fixed actions on different physics builds. This does not evaluate a policy."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from compare import read_episode
from state import Steps, environment, task_files

from faultline_robotics.libero import ACTIONS, BODIES, DISPLACEMENT, POSES
from faultline_robotics.libero_monitor import Monitor

CONTROLS = 160
WINDOW = (2500, 3900)
BOTTLE = "salad_dressing_1"


def replay(path, index, label, recorded_on, task, start):
    _, build, _ = read_episode(path, index, label)
    if build["mujoco"] != recorded_on:
        raise ValueError("Wrong source build")
    rows = pq.ParquetFile(path / "actions.parquet").read()
    a = np.column_stack([rows[k].to_numpy() for k in ACTIONS.names[2:]])[:CONTROLS]
    if len(a) != CONTROLS:
        raise ValueError("Too few reference actions")
    contacts = []
    body = BODIES.index(BOTTLE)
    with environment(1000 + index, task, start) as env:
        wrapper = Steps(env)
        with Monitor(env.env).attached() as monitor:
            for _ in range(10):
                monitor.advance(wrapper, np.array([0.0, 0, 0, 0, 0, 0, -1]))
            if not monitor.baseline():
                raise ValueError("Failed to settle")
            pair = {monitor.ids[0], monitor.ids[body]}
            original = env.sim.step

            def step():
                result = original()
                i = len(monitor.poses) - 1
                if WINDOW[0] < i < WINDOW[1]:
                    for contact in monitor.data.contact:
                        if set(monitor.model.geom_bodyid[contact.geom]) == pair:
                            contacts.append(i)
                            break
                return result

            env.sim.step = step
            for action in a:
                _, success, done = monitor.advance(wrapper, action.copy())
                if success or done:
                    raise ValueError("Task ended before the diagnostic window closed")
    tracked = np.asarray(monitor.poses)[:, 1:]
    ref = pq.ParquetFile(path / "poses.parquet").read()
    observed = np.column_stack([ref[k].to_numpy() for k in POSES.names[1:]])
    p = tracked.reshape(-1, len(BODIES), 7)[:, body]
    dist = np.linalg.norm(p[:, :3] - p[0, :3], axis=1)
    q = p[:, 3:] / np.linalg.norm(p[:, 3:], axis=1)[:, None]
    angle = 2 * np.arccos(np.clip(abs(q @ q[0]), 0, 1))
    exceed = np.flatnonzero(dist > DISPLACEMENT)
    return {
        "reset": index,
        "policy": label,
        "recorded_on": recorded_on,
        "executed_on": mujoco.__version__,
        "action_sha256": hashlib.sha256(a.astype("<f8").tobytes()).hexdigest(),
        "matches_recorded_poses": np.array_equal(tracked, observed[: len(tracked)]),
        "first_contact": contacts[0] if contacts else None,
        "last_contact": contacts[-1] if contacts else None,
        "contact_steps": len(contacts),
        "first_above_10_mm": int(exceed[0]) if len(exceed) else None,
        "peak_mm": float(dist.max() * 1000),
        "peak_step": int(dist.argmax()),
        "peak_rotation_rad": float(angle.max()),
        "end_mm": float(dist[-1] * 1000),
    }


def diagnose(examples):
    task, starts = task_files()
    runs = []
    for index in (3, 20):
        for label in ("A", "B"):
            for source in ("3.17.0", "3.3.7"):
                case = examples / source / label / f"reset-{index:02d}"
                run = replay(case, index, label, source, task, starts[index])
                print(json.dumps(run), flush=True)
                runs.append(run)
    return {
        "controls": CONTROLS,
        "contact_window_steps_exclusive": WINDOW,
        "body": BOTTLE,
        "target": BODIES[0],
        "experiments": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.examples)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
