"""Exercise real Meta-World Reach v3 with and without termination on success."""

import numpy as np
import pytest

from faultline_robotics import EpisodeEnd, GymnasiumRecorder, MotionLimit, Task, load, score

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
