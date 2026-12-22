"""The optional simulation suite exercises actual MuJoCo integrations."""

import numpy as np
import pytest

from faultline_robotics import Outcome, Recorder, Scenario, load, save, score
from faultline_robotics.cli import main

mj = pytest.importorskip("mujoco")
from faultline_robotics import sim  # noqa: E402


@pytest.mark.parametrize("spin", [0.0, 1.0])
def test_world_pose_matches_integrated_step(tmp_path, spin):
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002" gravity="0 0 0"/>
      <worldbody>
        <body name="target" pos="1 0 0"/>
        <body name="neighbor">
          <freejoint/>
          <geom type="sphere" size="0.025"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    data = mj.MjData(model)
    scenario = Scenario(steps=21, goal=(1, 0, 0), max_displacement=0.011)
    recorder = Recorder(scenario, settled=True, source="mujoco/timing")
    mj.mj_forward(model, data)
    sim.capture_pose(model, data, recorder, 0, released=True)
    integrated = [data.qpos.copy()]
    data.qvel[:] = [1, 0, 0, 0, 0, spin]
    for step in range(1, scenario.steps):
        mj.mj_step(model, data)
        integrated.append(data.qpos.copy())
        sim.capture_pose(model, data, recorder, step, released=True)

    trace = recorder.finish()
    save(trace, tmp_path / "motion")
    for recording in (trace, load(tmp_path / "motion")):
        rows = recording.samples
        actual = np.column_stack([rows[name].to_numpy() for name in rows.column_names[5:]])
        np.testing.assert_allclose(actual, integrated, atol=1e-9, rtol=0)
        report = score(recording)
        assert report.completion == Outcome.PASS
        assert report.constraint == Outcome.FAIL
        assert report.first_observed.step == 6
        assert report.first_observed.value == pytest.approx(0.012)


@pytest.mark.parametrize(
    "case,completion,constraint",
    [
        ("clean", Outcome.PASS, Outcome.PASS),
        ("bump", Outcome.PASS, Outcome.FAIL),
        ("miss", Outcome.FAIL, Outcome.PASS),
    ],
)
def test_scripted_transfer(case, completion, constraint, tmp_path, monkeypatch):
    # Compare recorded state to both free joints directly, independent of xpos.
    poses = []
    capture = sim.capture_pose

    def observe(model, data, recorder, step, *, released):
        poses.append(data.qpos.copy())
        capture(model, data, recorder, step, released=released)

    monkeypatch.setattr(sim, "capture_pose", observe)
    trace = sim.simulate(case)
    assert len(poses) == trace.scenario.steps == 1501
    rows = trace.samples
    qpos = np.asarray(poses)
    actual = np.column_stack([rows[name].to_numpy() for name in rows.column_names[2:]])
    np.testing.assert_allclose(actual, qpos[:, [0, 1, 2, 7, 8, 9, 10, 11, 12, 13]], atol=1e-9)
    assert rows["released"][1100].as_py() is False
    assert rows["released"][1101].as_py() is True
    report = score(trace)
    assert not report.issues
    assert (report.completion, report.constraint) == (completion, constraint)
    if case == "bump":
        distances = np.linalg.norm(qpos[:, 7:10] - qpos[0, 7:10], axis=1)
        first = np.flatnonzero(distances > trace.scenario.max_displacement)[0]
        assert report.first_observed.rule == "displacement_m"
        assert report.first_observed.step == first
        assert report.first_observed.value == pytest.approx(distances[first])
    save(trace, tmp_path / case)
    assert score(load(tmp_path / case)) == report


def test_settle_timeout_cannot_pass(tmp_path):
    trace = sim.simulate("clean", settle_timeout=24)
    assert not trace.settled and not len(trace.samples)
    save(trace, tmp_path / "timeout")
    assert score(load(tmp_path / "timeout")).verdict == Outcome.INSUFFICIENT_DATA


def test_simulator_warning_stops_recording(monkeypatch):
    capture = sim.capture_pose

    def warn_after_step(model, data, recorder, step, *, released):
        capture(model, data, recorder, step, released=released)
        if step == 10:
            data.warning[0].number = 1

    monkeypatch.setattr(sim, "capture_pose", warn_after_step)
    trace = sim.simulate("clean")
    assert len(trace.samples) == 11
    assert score(trace).verdict == Outcome.INSUFFICIENT_DATA


def test_simulate_cli(tmp_path):
    path = str(tmp_path / "bump")
    assert main(["simulate", "bump", path]) == 0
    assert main(["rescore", path]) == 1
