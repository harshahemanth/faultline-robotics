"""Optional end-to-end test in an existing robosuite 1.4.0 environment."""

import runpy
from copy import copy, deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import MujocoRecorder, compare, load

suite = pytest.importorskip("robosuite")
if suite.__version__ != "1.4.0":
    pytest.skip("This example targets robosuite 1.4.0", allow_module_level=True)
path = Path(__file__).resolve().parents[1] / "examples" / "robosuite_reach.py"
reach = SimpleNamespace(**runpy.run_path(str(path)))


def reference_episode(env, transitions, output):
    """Sample at the native sensor update using a separate copy of the integrated poses."""
    observation, settled = reach.prepare(env)
    goal = observation["cube_pos"] + [0, 0, 0.13]
    live = env.sim.data._data
    shadow = copy(live)
    direct = MujocoRecorder(
        env.sim.model._model,
        shadow,
        reach.TASK,
        policy_id="direct",
        seed=reach.SEED,
        settled=settled,
        completed=lambda data: np.linalg.norm(data.body("gripper0_eef").xpos - goal) <= 0.010,
    )
    assert direct.capture(0)
    update = env._update_observables
    samples = 0

    def observe(*args, **kwargs):
        nonlocal samples
        shadow.qpos[:] = live.qpos
        shadow.qvel[:] = live.qvel
        shadow.time = live.time
        samples += 1
        assert direct.capture(samples)
        return update(*args, **kwargs)

    env._update_observables = observe
    for action, (expected, reward, done, info) in transitions:
        actual, value, ended, details = env.step(action)
        assert (value, ended, details) == (reward, done, info)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    assert ended and samples == reach.TASK.steps - 1
    return direct.save(output)


@pytest.mark.parametrize("route, verdict", [("high", "PASS"), ("low", "FAIL")])
def test_native_reach_preserves_observations_and_matches_direct_recording(
    tmp_path, route, verdict
):
    traffic = []
    env = reach.make_env()
    step = env.step

    def collect(action):
        before = action.copy()
        result = step(action)
        traffic.append((before, deepcopy(result)))
        return result

    env.step = collect
    try:
        report = reach.record(env, route, tmp_path / route)
        assert "step" not in vars(env.sim)
    finally:
        env.close()
    assert report.completion == "PASS" and report.verdict == verdict
    actions = traffic[reach.SETTLE :]
    assert len(actions) == reach.ACTIONS
    env = reach.make_env()
    try:
        reference = reference_episode(env, actions, tmp_path / "direct")
    finally:
        env.close()
    assert report == reference
    assert load(tmp_path / route).samples.equals(load(tmp_path / "direct").samples)
    assert compare(tmp_path / route, tmp_path / "direct")["paired"] == 1
