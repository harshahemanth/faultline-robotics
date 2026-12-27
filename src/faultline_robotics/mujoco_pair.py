"""Compare two routes in MuJoCo. Run with python mujoco_pair.py runs/route."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from faultline_robotics import MujocoRecorder, Scenario, compare, save_report

SCENE = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="carrier" pos="-0.15 0 0">
      <freejoint name="drive"/>
      <geom type="sphere" size="0.023" mass="0.4"/>
    </body>
    <body name="parcel" pos="0 0.025 0">
      <freejoint/>
      <geom type="sphere" size="0.022" mass="0.15"/>
    </body>
  </worldbody>
</mujoco>
"""


def apply_policy(data, scenario, offset):
    # Replace this scripted velocity controller with your observation and action code.
    waypoints = [(-0.07, offset, 0), (0.07, offset, 0), scenario.goal]
    waypoint = waypoints[min(int(data.time / 0.5), 2)]
    # Read the free joint directly. Recording leaves live derived poses untouched.
    position = data.joint("drive").qpos[:3]
    data.joint("drive").qvel[:3] = np.clip(12 * (waypoint - position), -0.5, 0.5)


def record(model, scenario, policy_id, offset, output):
    # A new MjData restores the same fixed start for each policy in this scene.
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    # Both spheres start at rest in zero gravity. Use your settle check in other scenes.
    settled = bool(np.all(data.qvel == 0) and np.all(data.qacc == 0))
    recorder = MujocoRecorder(
        model,
        data,
        scenario,
        policy_id=policy_id,
        seed=0,
        settled=settled,
        # No gripper in this scene. For grasping, read the actual release state here.
        released=lambda data: True,
    )
    if recorder.capture(0):  # Settled baseline before the first action.
        for step in range(1, scenario.steps):
            if (step - 1) % scenario.control_interval == 0:
                apply_policy(data, scenario, offset)
            mj.mj_step(model, data)
            if not recorder.capture(step):  # Keep partial evidence on a simulation error.
                break
    result = recorder.save(output)
    print(f"{policy_id}  |  Completion {result.completion}  |  Motion {result.constraint}")
    if event := result.first_observed:
        metric = "displacement" if event.rule == "displacement_m" else "rotation"
        print(f"  {scenario.neighbor} crossed the {metric} limit at step {event.step}")
    for issue in result.issues:
        print(f"  {issue}")


def run(output: Path):
    # For your scene, use mj.MjModel.from_xml_path("scene.xml") and its body names.
    model = mj.MjModel.from_xml_string(SCENE)
    scenario = Scenario(
        target="carrier",
        neighbor="parcel",
        goal=(0.15, 0, 0),
        goal_radius=0.005,
        hold_steps=50,
        max_displacement=0.010,  # metres
        max_rotation=0.2,  # radians
        dt=float(model.opt.timestep),
        control_interval=10,
        steps=1001,  # Step zero plus 1,000 physics steps.
    )
    record(model, scenario, "detour", -0.06, output / "detour")
    record(model, scenario, "straight", 0.0, output / "straight")
    # Test the shortcut against the accepted route, then check the reverse change.
    regression = compare(output / "detour", output / "straight")
    save_report(regression, output / "regression")
    print(
        f"Shortcut  |  Gate {regression['verdict']}  |  {regression['counts']['regressed']} regressed"
    )
    print(f"Open {output / 'regression' / 'index.html'}")
    report = compare(output / "straight", output / "detour")
    save_report(report, output / "report")
    print(f"Detour    |  Gate {report['verdict']}  |  {report['counts']['improved']} improved")
    print(f"Open {output / 'report' / 'index.html'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for recordings and report")
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} already exists. Choose a new output directory.")
    try:
        report = run(output)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
