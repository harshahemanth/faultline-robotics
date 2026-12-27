"""Drive a slider into a goal, then switch off the motor for one second."""

import argparse
from pathlib import Path

import mujoco as mj

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    Outcome,
    SimulationInputs,
    Task,
    compare,
    save_report,
)

SCENE = """
<mujoco model="rail">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="slider">
      <joint name="rail" type="slide" axis="1 0 0" damping="5"/>
      <geom type="box" size=".01 .01 .01" mass=".25"/>
    </body>
    <body name="stop" pos=".20 0 0">
      <joint type="slide" axis="1 0 0" damping="2"/>
      <geom type="box" size=".01 .01 .01" mass=".25"/>
    </body>
  </worldbody>
  <actuator><motor joint="rail"/></actuator>
</mujoco>
"""
TASK = Task(
    steps=1001,
    control_interval=25,
    dt=0.002,
    stop_on_success=True,
    completion_id="slider-100-to-118-mm/v1",
    protected=(MotionLimit("stop"),),
)


def record(output, force):
    model = mj.MjModel.from_xml_string(SCENE)
    data = mj.MjData(model)
    # The model starts at rest without gravity or contact. No assets or randomization.
    inputs = SimulationInputs.from_bytes(
        scene=SCENE.encode(),
        start=data.qpos.tobytes() + data.qvel.tobytes(),
        configuration=b"rail/direct-force/v1",
    )
    monitor = MujocoRecorder(
        model,
        data,
        TASK,
        policy_id=f"push-{force:g}-N",
        seed=0,
        settled=True,
        inputs=inputs,
        completed=lambda state: 0.100 <= state.joint("rail").qpos[0] <= 0.118,
    )
    if monitor.capture(0):
        data.ctrl[0] = force
        for step in range(1, TASK.steps):
            mj.mj_step(model, data)
            if not monitor.capture(step) or monitor.success_step is not None:
                break
    primary = monitor.save(output)
    print(f"{force:g} N  |  Task {primary.completion}  |  Motion {primary.constraint}")
    if primary.completion != Outcome.PASS:
        return

    def motor_off():
        # The live simulation can continue. Apply the same command on both sides.
        data.ctrl[0] = 0
        mj.mj_step(model, data, nstep=TASK.control_interval)

    result = monitor.follow_up(motor_off, procedure="motor-off/v1", seconds=1)
    print(f"  Stayed in goal for 1 s  |  {result.outcome}")
    if result.first_loss_step is not None:
        print(f"  First loss at step {result.first_loss_step} (+{result.first_loss_s:g} s)")


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    before, after = root / "baseline", root / "candidate"
    record(before, 1.0)
    record(after, 2.5)
    result = compare(before, after, follow_up_seconds=1)
    save_report(result, root / "report")
    print(f"Open {root / 'report/index.html'}")
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[result["verdict"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for recordings and report")
    raise SystemExit(run(parser.parse_args().output))
