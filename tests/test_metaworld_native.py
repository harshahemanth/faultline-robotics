"""Exercise native Meta-World Reach and Drawer Open with the Gymnasium recorder."""

import numpy as np
import pytest

from faultline_robotics import (
    EpisodeEnd,
    GymnasiumRecorder,
    MotionLimit,
    Rule,
    Task,
    compare,
    load,
    max_joint_speed,
    score,
)

metaworld = pytest.importorskip("metaworld")
mj = pytest.importorskip("mujoco")


@pytest.mark.parametrize("seed", [7, 11, 19])
@pytest.mark.parametrize("terminate_on_success", [True, False], ids=["terminal", "manual"])
def test_reach_success_requires_environment_termination(tmp_path, seed, terminate_on_success):
    from metaworld.policies.sawyer_reach_v3_policy import SawyerReachV3Policy

    max_actions, warmup = 500, 10
    with metaworld.make_mt_envs(
        "reach-v3",
        seed=seed,
        terminate_on_success=terminate_on_success,
        max_episode_steps=max_actions,
    ) as env:
        base = env.unwrapped
        env.reset(seed=seed)
        poses = []
        for _ in range(warmup):
            obs, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
            assert not terminated and not truncated
            poses.append(base.data.body("obj").xpos.copy())
        assert max(np.linalg.norm(pose - poses[-1]) for pose in poses[-4:]) < 1e-4
        goal = obs[-3:].copy()

        def reached(data):
            # Refresh finger sites on the scratch state to check the goal independently.
            mj.mj_fwdPosition(base.model, data)
            tip = (data.site("leftEndEffector").xpos + data.site("rightEndEffector").xpos) / 2
            return np.linalg.norm(tip - goal) <= 0.05

        task = Task(
            steps=1 + (max_actions - warmup) * base.frame_skip,
            control_interval=base.frame_skip,
            dt=float(base.model.opt.timestep),
            protected=(MotionLimit("obj"),),
            completion_id="tool-within-50mm",
            early_success_key="success",
        )
        policy = SawyerReachV3Policy()
        recorder = GymnasiumRecorder(
            env, task, completed=reached, settled=True, seed=seed, policy_id="scripted-reach"
        )
        for actions in range(1, max_actions - warmup + 1):
            obs, _, terminated, truncated, info = recorder.step(policy.get_action(obs))
            if terminated or truncated or info["success"] == 1.0:
                integrations = actions * task.control_interval
                break
        else:
            pytest.fail("Reach ended without success, termination or a time limit")
        assert type(info["success"]) is float and info["success"] == 1.0
        assert terminated == terminate_on_success and not truncated
        report = recorder.save(tmp_path / "reach")

    trace = load(tmp_path / "reach")
    assert report == score(trace)
    assert len(trace.samples) == 1 + integrations < task.steps
    if terminate_on_success:
        assert trace.end == EpisodeEnd(
            integrations, terminated=True, truncated=False, success=True
        )
        assert report.verdict == "PASS"
    else:
        assert trace.end is None
        assert report.verdict == "INSUFFICIENT_DATA"


def _drawer_run(path, pull):
    from metaworld.policies.sawyer_drawer_open_v3_policy import SawyerDrawerOpenV3Policy

    seed, max_actions = 7, 200
    policy = SawyerDrawerOpenV3Policy()
    with metaworld.make_mt_envs("drawer-open-v3", seed=seed, terminate_on_success=True) as env:
        sim = env.unwrapped
        env.reset(seed=seed)
        for _ in range(100):
            obs, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0, 0.0, -1.0]))
            assert not (terminated or truncated)
        settled = np.max(np.abs(sim.data.qvel)) < 0.05
        assert isinstance(settled, np.bool_) and settled
        goal = sim.model.site("goal").pos.copy()

        def opened(data):
            # Meta-World measures the handle 16 cm in front of the drawer link.
            handle = data.body("drawer_link").xpos - [0.0, 0.16, 0.0]
            return np.linalg.norm(handle - goal) <= 0.03

        speed = Rule("Drawer speed", "1", max_value=0.65, unit="m/s")
        automatic = max_joint_speed("goal_slidey", m_s=0.65)
        task = Task(
            steps=1 + max_actions * sim.frame_skip,
            dt=float(sim.model.opt.timestep),
            control_interval=sim.frame_skip,
            completion_id="open-within-3cm-v1",
            early_success_key="success",
            rules=(speed, automatic),
        )
        recording = GymnasiumRecorder(
            env,
            task,
            completed=opened,
            settled=settled,
            seed=seed,
            policy_id=path.name,
            readings={speed.name: lambda data: abs(data.joint("goal_slidey").qvel[0])},
        )
        for _ in range(max_actions):
            action = policy.get_action(obs)
            action[1] = max(action[1], -pull)
            obs, _, terminated, truncated, info = recording.step(action)
            if terminated or truncated:
                break
        assert terminated and not truncated and info["success"] == 1.0
        result = recording.save(path)
        samples = load(path).samples
        assert samples[automatic.column].equals(samples[speed.column])
        assert result.completion == "PASS"
        return result


def test_drawer_speed_blocks_a_faster_pull_and_accepts_a_fresh_fix(tmp_path):
    accepted, faster, corrected = (tmp_path / name for name in ("accepted", "faster", "fixed"))
    assert _drawer_run(accepted, 0.25).verdict == "PASS"
    failure = _drawer_run(faster, 1.0)
    assert failure.constraint == "FAIL" and failure.first_observed.name == "Drawer speed"
    assert _drawer_run(corrected, 0.35).verdict == "PASS"
    assert compare(accepted, faster)["counts"]["regressed"] == 1
    fixed = compare(faster, corrected)
    assert fixed["verdict"] == "PASS" and fixed["counts"]["improved"] == 1
