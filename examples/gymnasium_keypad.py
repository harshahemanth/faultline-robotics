"""Record a Gymnasium keypad at MuJoCo's physics rate. No renderer is needed."""

import argparse
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    Task,
    TaskReport,
    compare,
    save_report,
)

SCENE = """
<mujoco model="keypad">
  <option timestep="0.001" gravity="0 0 0" integrator="RK4"/>
  <worldbody>
    <body name="confirm">
      <joint name="confirm" type="slide" axis="0 0 -1" stiffness="100" damping="2"/>
      <geom type="box" size="0.012 0.012 0.004" mass="0.01"/>
    </body>
    <body name="cancel" pos="0.03 0 0">
      <joint name="cancel" type="slide" axis="0 0 -1" stiffness="158" damping="0.1"/>
      <geom type="box" size="0.012 0.012 0.004" mass="0.01"/>
    </body>
  </worldbody>
</mujoco>
"""
SUBSTEPS = 50
TASK = Task(
    steps=1 + 3 * SUBSTEPS,
    dt=0.001,
    control_interval=SUBSTEPS,
    completion_id="press-confirm-5mm-v1",
    hold_steps=25,
    protected=(MotionLimit("cancel", max_displacement=0.003),),
)


def confirmed(data: mj.MjData) -> bool:
    return bool(data.joint("confirm").qpos[0] >= 0.005)


class Keypad(gym.Env):
    """Each action holds two key forces in newtons. Observations are depths in metres."""

    def __init__(self):
        self.model = mj.MjModel.from_xml_string(SCENE)
        self.data = mj.MjData(self.model)
        self.action_space = gym.spaces.Box(0.0, 1.0, (2,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(-0.05, 0.05, (2,), dtype=np.float64)
        self.after_physics: Callable[[int], bool] | None = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.after_physics = None
        self.physics_step = 0
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        return self.data.qpos.copy(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Expected two key forces between 0 and 1 N")
        self.data.qfrc_applied[:] = action
        for _ in range(SUBSTEPS):
            mj.mj_step(self.model, self.data)
            self.physics_step += 1
            if self.after_physics is not None and not self.after_physics(self.physics_step):
                self.after_physics = None
        finished = self.physics_step >= TASK.steps - 1
        return self.data.qpos.copy(), float(confirmed(self.data)), finished, False, {}


def record(env, output: Path, *, bump: bool):
    """Reset first, attach to this episode only and preserve an early ending."""
    seed = 7
    observation, _ = env.reset(seed=seed)
    keypad = env.unwrapped
    data = keypad.data
    recorder = MujocoRecorder(
        keypad.model,
        data,
        TASK,
        completed=confirmed,
        policy_id="both-keys" if bump else "confirm-only",
        seed=seed,
        # This gravity-free model resets to a stationary spring equilibrium.
        settled=bool(np.all(data.qvel == 0) and np.all(data.qacc == 0)),
    )
    observed = abs(observation[1])
    if recorder.capture(0):
        keypad.after_physics = recorder.capture
        try:
            for forces in [(0, 0), (0.8, 0.4 if bump else 0), (0.8, 0)]:
                observation, _, terminated, truncated, _ = env.step(
                    np.array(forces, dtype=float)
                )
                observed = max(observed, abs(observation[1]))
                if terminated or truncated or keypad.after_physics is None:
                    break
        finally:
            keypad.after_physics = None
    return recorder.save(output), observed


def run(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    baseline, candidate = output / "both-keys", output / "confirm-only"
    with Keypad() as env:
        before, observed = record(env, baseline, bump=True)
        after, _ = record(env, candidate, bump=False)
    result = compare(baseline, candidate)
    save_report(result, output / "report")
    print(f"Gymnasium observations show at most {observed * 1000:.2f} mm of Cancel movement.")
    if isinstance(before, TaskReport):
        for check in before.checks:
            if (
                check.rule == "displacement_m"
                and check.first_observed
                and check.peak is not None
            ):
                print(
                    f"Cancel crossed {check.limit * 1000:g} mm at physics step "
                    f"{check.first_observed.step} and peaked at {check.peak * 1000:.2f} mm."
                )
    print(f"Both keys  {before.verdict}  |  Confirm only  {after.verdict}")
    print(f"Open {output / 'report/index.html'}")
    return 0 if result["verdict"] == "PASS" and result["counts"]["improved"] == 1 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for both runs and the report")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.output))
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new output directory.")
