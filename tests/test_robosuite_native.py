"""Compare native Panda recordings with independent post-integration captures."""

from copy import copy, deepcopy

import numpy as np
import pytest

from faultline_robotics import MujocoRecorder, compare, load
from faultline_robotics import robosuite_reach as reach

suite = pytest.importorskip("robosuite")
if suite.__version__ not in {"1.4.0", "1.5.2"}:
    pytest.skip("Reference scenes target robosuite 1.4.0 and 1.5.2", allow_module_level=True)

MODES = (
    [(None, "")] if suite.__version__ == "1.4.0" else [(None, "default-"), (False, "classic-")]
)


def reference_episode(env, transitions, output):
    """Sample at the native sensor update using a separate copy of the integrated poses."""
    observation, settled = reach.prepare(env)
    goal = observation["cube_pos"] + [0, 0, 0.13]
    eef = "gripper0_eef" if suite.__version__ == "1.4.0" else "gripper0_right_eef"
    live = env.sim.data._data
    shadow = copy(live)
    direct = MujocoRecorder(
        env.sim.model._model,
        shadow,
        reach.TASK,
        policy_id="direct",
        seed=reach.SEED,
        settled=settled,
        completed=lambda data: np.linalg.norm(data.body(eef).xpos - goal) <= 0.010,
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
    for action, (expected, reward, done, info), qpos, qvel in transitions:
        actual, value, ended, details = env.step(action)
        assert (value, ended, details) == (reward, done, info)
        np.testing.assert_array_equal(live.qpos, qpos)
        np.testing.assert_array_equal(live.qvel, qvel)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    assert ended and samples == reach.TASK.steps - 1
    return direct.save(output)


@pytest.mark.parametrize(
    "lite, route, verdict",
    [
        pytest.param(lite, route, verdict, id=f"{prefix}{route}-{verdict}")
        for lite, prefix in MODES
        for route, verdict in (("high", "PASS"), ("low", "FAIL"))
    ],
)
def test_native_reach_preserves_observations_and_matches_direct_recording(
    tmp_path, lite, route, verdict
):
    traffic = []
    env = reach.make_env(lite_physics=lite)
    if suite.__version__ == "1.5.2":
        assert env.lite_physics is (lite is None)
    step = env.step

    def collect(action):
        before = action.copy()
        result = step(action)
        data = env.sim.data._data
        traffic.append((before, deepcopy(result), data.qpos.copy(), data.qvel.copy()))
        return result

    env.step = collect
    try:
        report = reach.record(env, route, tmp_path / route)
        assert {"step", "step1", "step2"}.isdisjoint(vars(env.sim))
    finally:
        env.close()
    assert report.completion == "PASS" and report.verdict == verdict
    actions = traffic[reach.SETTLE :]
    assert len(actions) == reach.ACTIONS
    env = reach.make_env(lite_physics=lite)
    try:
        reference = reference_episode(env, actions, tmp_path / "direct")
    finally:
        env.close()
    assert report == reference
    assert load(tmp_path / route).samples.equals(load(tmp_path / "direct").samples)
    assert compare(tmp_path / route, tmp_path / "direct")["paired"] == 1
