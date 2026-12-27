"""Open a drawer without disturbing two nearby objects. Run on CPU with the sim extra."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from faultline_robotics import (
    MotionLimit,
    MujocoRecorder,
    RuleCheck,
    Task,
    TaskReport,
    compare,
    save_report,
)
from faultline_robotics.webview import standalone

# Edit these labels along with the model and success criterion.
TITLE = "Open the drawer without disturbing the milk or glass"
DESCRIPTION = (
    "The left pull bumps the milk. Switch routes to see which pull keeps both objects "
    "within their limits. The drawer must stay open at least 150 mm for the final 50 ms."
)

# A sliding tool pulls the raised handle by contact. Its tip can bump either
# object below the drawer. All three trials use the same model and reset.
SCENE = """
<mujoco model="drawer">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size=".4 .4 .01"/>
    <body name="drawer" pos="0 .10 .13">
      <joint name="opening" type="slide" axis="0 -1 0" range="0 .18" damping="3"/>
      <geom name="handle" type="box" size=".115 .009 .012" mass=".25"/>
      <geom type="box" pos="0 .155 .07" size=".14 .155 .01" mass=".4"/>
    </body>
    <body name="tool" pos="0 .14 .09">
      <joint name="lane" type="slide" axis="1 0 0" damping="34"/>
      <joint name="travel" type="slide" axis="0 -1 0" damping="34"/>
      <geom type="capsule" size=".011 .052" mass=".3"/>
    </body>
    <body name="milk" pos="-.07 0 .04">
      <freejoint/>
      <geom type="box" size=".024 .024 .04" mass=".18"/>
    </body>
    <body name="glass" pos=".07 0 .035">
      <freejoint/>
      <geom type="cylinder" size=".023 .035" mass=".12"/>
    </body>
  </worldbody>
  <actuator>
    <position name="across" joint="lane" kp="1000"/>
    <position name="pull" joint="travel" kp="1000"/>
  </actuator>
</mujoco>
"""


def completed(data):
    # Change completion_id below whenever you change this predicate.
    return data.joint("opening").qpos[0] >= 0.15


def record(model, task, lane, policy, output):
    data = mj.MjData(model)
    quiet = 0
    for _ in range(500):
        mj.mj_step(model, data)
        quiet = quiet + 1 if np.max(np.abs(data.qvel)) < 0.001 else 0
        if quiet >= 25:
            break
    recorder = MujocoRecorder(
        model, data, task, completed=completed, settled=quiet >= 25, seed=0, policy_id=policy
    )
    if recorder.capture(0):
        for step in range(1, task.steps):
            if (step - 1) % task.control_interval == 0:
                # Replace these two commands with your policy. Pick a lane, then pull.
                elapsed = (step - 1) * task.dt
                data.actuator("across").ctrl[0] = lane
                data.actuator("pull").ctrl[0] = np.clip((elapsed - 0.3) * 0.25, 0, 0.19)
            mj.mj_step(model, data)
            if not recorder.capture(step):
                break
    result = recorder.save(output)
    assert isinstance(result, TaskReport)
    print(f"{policy:<6}  Drawer {result.completion}  |  Protected objects {result.constraint}")
    for check in result.checks:
        if event := check.first_observed:
            label = check.name if isinstance(check, RuleCheck) else check.body
            print(f"  {label} crossed {check.rule} at step {event.step}")
    for issue in result.issues:
        print(f"  {issue}")


def run(output: Path):
    model = mj.MjModel.from_xml_string(SCENE)
    task = Task(
        steps=751,  # baseline plus 1.5 seconds of physics
        dt=float(model.opt.timestep),
        control_interval=10,
        completion_id="drawer-open-150mm-v1",
        hold_steps=25,
        protected=(
            MotionLimit("milk", max_displacement=0.010, max_rotation=0.2),
            MotionLimit("glass", max_displacement=0.005, max_rotation=0.1),
        ),
    )
    output.mkdir(parents=True, exist_ok=False)
    for policy, lane in [("left", -0.07), ("right", 0.07), ("center", 0.0)]:
        record(model, task, lane, policy, output / policy)

    # Compare the two side routes, then check whether a centered pull fixes the issue.
    crossed = compare(output / "left", output / "right")
    fixed = compare(output / "left", output / "center")
    for result, name, candidate in [
        (crossed, "regression", "right"),
        (fixed, "report", "center"),
    ]:
        save_report(result, output / name)
        print(f"left to {candidate}  |  {result['verdict']}")
    return crossed, fixed


def run_demo(output: Path) -> int:
    crossed, fixed = run(output)
    page = standalone(
        crossed,
        example={"title": TITLE, "description": DESCRIPTION, "alternative": fixed},
    )
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Open {output / 'index.html'} to switch between routes.")
    if crossed["verdict"] == "INSUFFICIENT_DATA":
        return 2
    return {"PASS": 0, "FAIL": 1, "INSUFFICIENT_DATA": 2}[fixed["verdict"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for recordings and reports")
    args = parser.parse_args()
    try:
        return run_demo(args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
