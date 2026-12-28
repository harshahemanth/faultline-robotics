"""Record both runs of the Faultline MuJoCo demo in a new directory.

python -m pip install "faultline-robotics[sim]==0.1.0a9" "mujoco==3.17.0"
python bump.py
"""

import json
import math
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np

from faultline_robotics import MujocoRecorder, Scenario, compare, save_report
from faultline_robotics.webview import standalone

# SI units. Both objects are constrained to a tabletop plane. Only the block
# has motors. The other slide has a spring, a damper and no actuation.
SCENE = """<mujoco model="Spring-mounted cylinder">
  <option timestep="0.002" integrator="implicitfast" tolerance="1e-12"/>
  <default>
    <geom condim="1" solref="0.005 1" solimp=".97 .99 .001"/>
  </default>
  <worldbody>
    <site name="goal" pos=".300 0 .014" size=".005"/>
    <body name="block" pos="0 0 .014">
      <joint name="x" type="slide" axis="1 0 0" damping="1"/>
      <joint name="y" type="slide" axis="0 1 0" damping="1"/>
      <geom name="block" type="box" size=".022 .022 .014" mass=".18"/>
    </body>
    <body name="cylinder" pos=".150 -.050 .014">
      <joint name="spring" type="slide" axis="0 1 0" stiffness="38" damping="2.4"/>
      <geom name="cylinder" type="cylinder" size=".022 .014" mass=".055"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x"/>
    <motor joint="y"/>
  </actuator>
</mujoco>"""

STEPS = 1000
RELEASE = 900


def drive(model, data, step, clear):
    """Same x command in both runs. Change only the lateral approach."""
    if step >= RELEASE:
        data.ctrl[:] = 0
        return
    phase = math.pi * min(step / 800, 1.0)
    cosine = math.cos(phase)
    x = 0.5 * model.site("goal").pos[0] * (1 - 0.2 * cosine - 0.8 * cosine**3)
    y = 0.036 * math.sin(phase) ** 2 if clear else -0.028 * math.sin(phase) ** 20
    gain = 2500
    damping = 2 * math.sqrt(model.body("block").mass[0] * gain)
    data.ctrl[:] = gain * (np.array([x, y]) - data.qpos[:2]) - damping * data.qvel[:2]


def contacts(model, sample, pair):
    """Use MuJoCo's actual contact list, independent of the displacement check."""
    points = []
    for index, contact in enumerate(sample.contact):
        if set(contact.geom) != set(pair):
            continue
        force = np.zeros(6)
        mj.mj_contactForce(model, sample, index, force)
        points.append(
            dict(
                position_m=contact.pos.tolist(),
                distance_m=float(contact.dist),
                normal_N=float(force[0]),
            )
        )
    return points


def record(model, folder, clear):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if data.ncon or np.any(data.qvel) or np.any(data.qacc):
        raise RuntimeError("Expected a settled start with separated objects")
    goal = model.site("goal")
    scenario = Scenario(
        steps=STEPS + 1,
        dt=float(model.opt.timestep),
        control_interval=1,
        target="block",
        neighbor="cylinder",
        goal=tuple(map(float, goal.pos)),
        goal_radius=float(goal.size[0]),
        hold_steps=50,
        max_displacement=0.010,
    )
    pair = model.geom("block").id, model.geom("cylinder").id
    name = "clear" if clear else "bump"
    samples = []

    def measure(sample):
        # The recorder refreshes a copy of this exact step before the callback.
        # Never use the post-integration pose with the previous step's contacts.
        index = len(samples)
        samples.append(
            dict(
                step=index,
                time_s=float(sample.time),
                distance_m=mj.mj_geomDistance(model, sample, *pair, 1.0, None),
                contacts=contacts(model, sample, pair),
            )
        )
        return index >= RELEASE and not np.any(sample.ctrl)

    recorder = MujocoRecorder(
        model,
        data,
        scenario,
        settled=True,
        policy_id=name,
        seed=0,
        released=measure,
    )
    for step in range(STEPS + 1):
        drive(model, data, step, clear)
        if not recorder.capture(step):
            raise RuntimeError(f"{name} recording interrupted at physics step {step}")
        if step < STEPS:
            mj.mj_step(model, data)
    recorder.save(folder / name)
    (folder / f"{name}-contacts.json").write_text(
        json.dumps(samples, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    touching = [row for row in samples if row["contacts"]]
    closest = 1000 * min(row["distance_m"] for row in samples)
    if clear:
        if touching or closest <= 0:
            raise RuntimeError("Expected the fixed path to clear the cylinder")
        print(f"Fix          No contact. Minimum gap {closest:.2f} mm.")
    else:
        if not touching or not any(
            point["normal_N"] > 0 for row in touching for point in row["contacts"]
        ):
            raise RuntimeError("Expected physical contact in the regression")
        print(
            f"Regression   First contact at step {touching[0]['step']}. "
            f"Contact at {len(touching)} of {len(samples)} samples."
        )


def build(folder):
    model = mj.MjModel.from_xml_string(SCENE)
    folder.mkdir()
    (folder / "scene.xml").write_text(SCENE + "\n", encoding="utf-8")
    print(f"MuJoCo {mj.mj_versionString()} · Faultline {version('faultline-robotics')}")
    record(model, folder, clear=False)
    record(model, folder, clear=True)
    regression = compare(folder / "clear", folder / "bump")
    fix = compare(folder / "bump", folder / "clear")
    regression["labels"] = {"baseline": "Clear path", "candidate": "Bump"}
    fix["labels"] = {"baseline": "Bump", "candidate": "Clear path"}
    if (
        regression["verdict"] != "FAIL"
        or regression["counts"]["regressed"] != 1
        or fix["verdict"] != "PASS"
        or fix["counts"]["improved"] != 1
    ):
        raise RuntimeError("The recorded pair did not reproduce the expected verdicts")
    case = regression["cases"][0]
    bump = case["candidate"]
    if (
        bump["completion"] != "PASS"
        or case["baseline"]["completion"] != "PASS"
        or not bump["last_mm"] < bump["limit_mm"] < bump["peak_mm"]
    ):
        raise RuntimeError("Expected two placements and one temporary displacement violation")
    print(
        f"Both reached the goal. Cylinder peak {bump['peak_mm']:.2f} mm "
        f"at step {bump['peak_step']}. Final displacement {bump['last_mm']:.3g} mm."
    )
    save_report(regression, folder / "regression")
    save_report(fix, folder / "fix")
    page = standalone(
        regression,
        example={
            "mode": "MuJoCo simulation",
            "title": "Both runs reach the goal.",
            "description": (
                f"The block pushes a spring-mounted cylinder {bump['peak_mm']:.1f} mm. "
                f"It returns within {bump['limit_mm']:g} mm before the end. "
                "The fixed path avoids contact."
            ),
            "choices": ["Regression", "Fix"],
            "alternative": fix,
        },
    )
    (folder / "index.html").write_text(page, encoding="utf-8")
    print(f"Open {folder / 'index.html'} to compare the two recordings.")


if __name__ == "__main__":
    output = Path("bump-demo")
    if output.exists():
        raise SystemExit("bump-demo already exists. Run in a new directory to keep both copies.")
    build(output)
