"""Turn a bottle by 90 degrees. Block a controller that tips it during the turn."""

import argparse
import math
from pathlib import Path

import mujoco as mj

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    Task,
    compare,
    save_report,
    stays_upright,
)

# Two driven hinges model a bottle held in a rotating fixture.
SCENE = """
<mujoco model="bottle">
  <option timestep=".002" integrator="implicitfast"/>
  <worldbody>
    <body name="bottle" pos="0 0 .12">
      <joint name="turn" axis="0 0 1" damping=".09" armature=".002"/>
      <joint name="lean" axis="0 1 0" damping=".09" armature=".002"/>
      <geom type="cylinder" size=".035 .08" mass=".18"/>
      <geom type="cylinder" size=".016 .02" pos="0 0 .1" mass=".02"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="turn" kp="1"/>
    <position joint="lean" kp="1"/>
  </actuator>
</mujoco>
"""
TASK = Task(
    steps=1001,
    dt=0.002,
    control_interval=25,
    completion_id="quarter-turn-within-0.01rad-v1",
    hold_steps=50,
    protected=(MotionLimit("bottle"),),
)


def record(model, route, output):
    data = mj.MjData(model)
    # The vertical fixture starts at rest, with both joint targets at zero.
    mj.mj_forward(model, data)
    recorder = MujocoRecorder(
        model,
        data,
        TASK,
        seed=0,
        policy_id=route,
        settled=bool(max(abs(data.qacc)) < 1e-9),
        completed=lambda d: abs(d.joint("turn").qpos[0] - math.pi / 2) < 0.01,
    )
    for step in range(TASK.steps):
        if not recorder.capture(step) or step == TASK.steps - 1:
            break
        if step % TASK.control_interval == 0:
            tick = step // TASK.control_interval
            data.ctrl[0] = min(tick / 16, 1) * math.pi / 2
            data.ctrl[1] = 0.45 if route == "tip" and 9 <= tick < 13 else 0.0
        mj.mj_step(model, data)
    recorder.save(output)


def run(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    model = mj.MjModel.from_xml_string(SCENE)
    for route in ("spin", "tip"):
        record(model, route, output / route)
    result = compare(
        output / "spin", output / "tip", upright=stays_upright("bottle", max_tilt=0.2)
    )
    save_report(result, output / "report")
    print(f"Gate {result['verdict']} · Open {output / 'report/index.html'}")
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[result["verdict"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for recordings and report")
    try:
        raise SystemExit(run(parser.parse_args().output))
    except FileExistsError as error:
        parser.error(f"{error.filename} already exists. Choose a new directory.")
    except (ValueError, OSError) as error:
        parser.error(str(error))
