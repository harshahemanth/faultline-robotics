"""Press Confirm without hitting Cancel. Run with Gymnasium and MuJoCo."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from faultline_robotics import GymnasiumRecorder, MotionLimit, Task, compare, save_report

SCENE = """
<mujoco model="buttons">
  <option timestep="0.005" gravity="0 0 0" integrator="RK4"/>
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
  <actuator>
    <motor joint="confirm" ctrlrange="0 1" ctrllimited="true"/>
    <motor joint="cancel" ctrlrange="0 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""

TASK = Task(
    steps=31,  # Initial pose and up to three actions of ten integrations each.
    dt=0.005,
    control_interval=10,
    completion_id="confirm-depth-5mm-v1",
    early_success_key="is_success",
    hold_steps=3,
    protected=(MotionLimit("cancel", max_displacement=0.003),),
)


def confirmed(data):
    return bool(data.joint("confirm").qpos[0] >= 0.005)


def make_env():
    """A standard Gymnasium MuJoCo loop. No Faultline hooks in the environment."""
    from gymnasium import spaces
    from gymnasium.envs.mujoco import MujocoEnv

    class Buttons(MujocoEnv):
        metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 20}

        def reset_model(self):
            self.set_state(self.init_qpos, self.init_qvel)
            return self.data.qpos.copy()

        def step(self, action):
            self.do_simulation(action, self.frame_skip)
            success = confirmed(self.data)
            return (
                self.data.qpos.copy(),
                float(success),
                success,
                False,
                {"is_success": success},
            )

    with TemporaryDirectory() as directory:
        path = Path(directory) / "buttons.xml"
        path.write_text(SCENE)
        return Buttons(str(path), 10, spaces.Box(-0.05, 0.05, (2,), dtype=np.float64))


def record(env, output, policy, actions):
    env.reset(seed=7)
    data = env.unwrapped.data
    # This scene resets at rest, with both springs unloaded.
    settled = bool(np.all(data.qvel == 0) and np.all(data.qacc == 0))
    recorder = GymnasiumRecorder(
        env, TASK, completed=confirmed, seed=7, policy_id=policy, settled=settled
    )
    observed = 0.0
    for action in actions:
        observation, _, terminated, truncated, _ = recorder.step(np.asarray(action))
        observed = max(observed, abs(observation[1]))
        if terminated or truncated:
            break
    report = recorder.save(output)
    print(f"{policy}  |  Task {report.completion}  |  Motion {report.constraint}")
    return observed


def run(output: Path) -> int:
    if output.exists():
        raise FileExistsError(output)
    baseline, candidate = output / "baseline", output / "candidate"
    with make_env() as env:
        output.mkdir(parents=True, exist_ok=False)
        record(env, baseline, "careful", [(0, 0), (0.8, 0)])
        observed = record(env, candidate, "shortcut", [(0.8, 0.4)])
    result = compare(baseline, candidate)
    result["labels"] = {"baseline": "Careful", "candidate": "Shortcut"}
    save_report(result, output / "report")
    print(f"At observation times Cancel moved at most {observed * 1000:.2f} mm.")
    if result["paired"]:
        after = result["cases"][0]["candidate"]
        if event := after["first_observed"]:
            print(
                f"Cancel crossed 3 mm at step {event['step']} and peaked at {after['peak_mm']:.2f} mm."
            )
    print(f"Open {output / 'report/index.html'}")
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[result["verdict"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for both recordings")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.output))
    except FileExistsError:
        parser.error("Choose a new output directory")
    except ImportError as error:
        parser.error(f"{error}. Install the gymnasium extra in the same Python environment.")
