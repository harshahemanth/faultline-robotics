"""Headless MuJoCo fixtures with an idealized switchable grasp."""

from collections.abc import Callable
from copy import copy

import mujoco as mj
import numpy as np

from .controllers import RELEASE_AFTER, lift, waypoints
from .trace import Recorder, Scenario, Trace

STATE = mj.mjtState.mjSTATE_INTEGRATION

TABLETOP = """
<mujoco model="transfer">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.4 0.01"/>
    <body name="target" pos="-0.16 0 0.025">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" mass="0.1"/>
    </body>
    <body name="neighbor" pos="0 0 0.025">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" mass="0.1"/>
    </body>
    <body name="gripper" mocap="true" pos="-0.16 0 0.095">
      <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
    <site name="goal" pos="0.16 0 0.025" size="0.02"/>
  </worldbody>
  <equality>
    <weld name="grasp" body1="gripper" body2="target" active="false"
          relpose="0 0 -0.07 1 0 0 0" solref="0.008 1"/>
  </equality>
</mujoco>
"""


def _valid(data: mj.MjData) -> bool:
    return bool(
        not data.warning.number.any()
        and np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
    )


def refresh_measurements(model: mj.MjModel, sample: mj.MjData) -> None:
    """Run forward dynamics once on a private, restored integration state."""
    # Forward dynamics would invoke process-wide hooks a second time. Their
    # external state cannot be copied with mjSTATE_INTEGRATION. Never unset them.
    for name, getter in (
        ("control", mj.get_mjcb_control),
        ("passive", mj.get_mjcb_passive),
        ("contactfilter", mj.get_mjcb_contactfilter),
        ("sensor", mj.get_mjcb_sensor),
        ("act_dyn", mj.get_mjcb_act_dyn),
        ("act_gain", mj.get_mjcb_act_gain),
        ("act_bias", mj.get_mjcb_act_bias),
        ("time", mj.get_mjcb_time),
    ):
        if getter() is not None:
            raise RuntimeError(
                f"Cannot refresh recorded forces and sensors without re-entering mjcb_{name}. "
                "Use TaskRecorder with measurements from your own physics loop."
            )

    # An asleep body can be absent from the live contact set. The integration
    # state alone cannot reconstruct MuJoCo's separate sleep bookkeeping.
    if model.opt.enableflags & getattr(mj.mjtEnableBit, "mjENBL_SLEEP", 0):
        raise RuntimeError(
            "Cannot refresh recorded contacts with MuJoCo sleeping enabled. "
            "Use TaskRecorder with measurements from your own physics loop."
        )

    # A disabled or unwritten sensor must not inherit zero or an earlier value.
    sample.sensordata.fill(np.nan)
    mj.mj_forward(model, sample)
    # Without an acceleration/force sensor MuJoCo can omit body wrenches.
    mj.mj_rnePostConstraint(model, sample)
    if not _valid(sample) or not all(
        np.isfinite(values).all()
        for values in (sample.qacc, sample.efc_force, sample.cfrc_ext, sample.actuator_force)
    ):
        raise RuntimeError("Invalid MuJoCo dynamics while refreshing recorded forces")
    if not np.isfinite(sample.sensordata).all():
        raise RuntimeError(
            "MuJoCo did not refresh every sensor. Check for disabled or missing sensors "
            "or supply measured values with TaskRecorder."
        )


def _settle(model, data, timeout_steps):
    # Both boxes are free joints with three linear and three angular speeds each.
    quiet = 0
    for _ in range(timeout_steps):
        mj.mj_step(model, data)
        if not _valid(data):
            return False
        speeds = np.linalg.norm(data.qvel.reshape(2, 2, 3), axis=2)
        quiet = quiet + 1 if (speeds[:, 0] < 0.001).all() and (speeds[:, 1] < 0.01).all() else 0
        if quiet >= 25:
            return True
    return False


def capture_pose(
    model,
    data,
    recorder: Recorder,
    step: int,
    *,
    released: bool | Callable[[mj.MjData], bool | None],
) -> None:
    """Copy world poses and give callable release checks fresh measurements."""
    if callable(released):
        data = copy(data)
        refresh_measurements(model, data)
        signal = released(data)
    else:
        mj.mj_kinematics(model, data)
        signal = released
    _record_pose(data, recorder, step, released=signal)


def _record_pose(
    data: mj.MjData, recorder: Recorder, step: int, *, released: bool | None
) -> None:
    """Copy poses from a state already synchronized to this physics step."""
    target = data.body(recorder.scenario.target)
    neighbor = data.body(recorder.scenario.neighbor)
    recorder.capture(
        step,
        target_xyz=target.xpos,
        released=released,
        neighbor_xyz=neighbor.xpos,
        neighbor_wxyz=neighbor.xquat,
    )


def scenario_for(model, integrations=1500):
    goal_x, goal_y, goal_z = model.site("goal").pos
    return Scenario(
        steps=integrations + 1,
        dt=float(model.opt.timestep),
        goal=(float(goal_x), float(goal_y), float(goal_z)),
        control_interval=1,
        hold_steps=100,
    )


def integration_state(model, data):
    state = np.empty(mj.mj_stateSize(model, STATE))
    mj.mj_getState(model, data, state, STATE)
    return state


def _transfer(model, case, *, start=None, integrations=1500, settle_timeout=500):
    """Return the trace and the actual pre-action integration state, if settled."""
    path = waypoints(case)
    if integrations < 1300:
        raise ValueError("Episode must include the entire transfer")
    data = mj.MjData(model)
    scenario = scenario_for(model, integrations)
    grasp = model.equality("grasp").id
    if start is None:
        settled = _settle(model, data, settle_timeout)
    else:
        mj.mj_setState(model, data, start, STATE)
        settled = _valid(data)
    recorder = Recorder(
        scenario, settled=settled, source=f"mujoco/{mj.__version__}/scripted/{case}"
    )
    if not settled:
        return recorder.finish(), None

    initial = integration_state(model, data)
    capture_pose(model, data, recorder, 0, released=not data.eq_active[grasp])
    segment = 0
    for step in range(1, scenario.steps):
        holding = step <= RELEASE_AFTER
        if path is None:
            # capture_pose refreshed these observations after the last integration.
            data.mocap_pos[0] = lift(
                data.body(scenario.target).xpos,
                data.body(scenario.neighbor).xpos,
                data.mocap_pos[0],
                scenario.goal,
                holding,
            )
        elif segment + 1 < len(path):
            start_step, x0, z0 = path[segment]
            end, x1, z1 = path[segment + 1]
            t = (step - start_step) / (end - start_step)
            blend = t * t * (3 - 2 * t)
            data.mocap_pos[0] = (x0 + blend * (x1 - x0), 0, z0 + blend * (z1 - z0))
            if step == end:
                segment += 1
        data.eq_active[grasp] = holding
        mj.mj_step(model, data)
        if not _valid(data):
            # Keep the planned horizon. The scorer rejects a partial pass and
            # retains any confirmed violation preceding a simulator fault.
            break
        capture_pose(model, data, recorder, step, released=not data.eq_active[grasp])
    return recorder.finish(), initial


def simulate(case: str, *, integrations: int = 1500, settle_timeout: int = 500) -> Trace:
    """Run a scripted transfer, including the settled reference at step zero."""
    model = mj.MjModel.from_xml_string(TABLETOP)
    trace, _ = _transfer(model, case, integrations=integrations, settle_timeout=settle_timeout)
    return trace
