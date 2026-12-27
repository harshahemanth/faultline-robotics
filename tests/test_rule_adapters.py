"""Check rule inputs against the actual integrations, including terminal actions."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from faultline_robotics import (
    GymnasiumRecorder,
    MujocoRecorder,
    Rule,
    Task,
    compare,
    custom_rules,
    evaluate_mujoco,
    fetch_push,
    load,
    score,
)
from faultline_robotics.cli import main
from faultline_robotics.gymnasium_buttons import confirmed, make_env


def test_fetch_example_can_be_copied_with_only_the_base_package(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "--example", "fetch"]) == 0
    assert (tmp_path / "fetch_push.py").read_bytes() == Path(fetch_push.__file__).read_bytes()
    assert "python fetch_push.py runs/fetch" in capsys.readouterr().out
    assert main(["init", "--example", "fetch"]) == 2


def test_rules_example_can_be_copied_with_only_the_base_package(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "--example", "rules"]) == 0
    copied = tmp_path / "custom_rules.py"
    assert copied.read_bytes() == Path(custom_rules.__file__).read_bytes()
    assert "python custom_rules.py runs/rules" in capsys.readouterr().out
    assert main(["init", "--example", "rules"]) == 2


@pytest.fixture
def physics():
    return pytest.importorskip("mujoco")


def test_measurements_match_independent_integration(physics, tmp_path):
    pytest.importorskip("gymnasium")
    root = tmp_path / "run"
    assert custom_rules.run(root) == 0
    result = load(root / "shortcut")
    assert result.end.step == 10 and result.end.success is True
    positions, velocities = [], []
    with make_env() as reference:
        reference.reset(seed=7)
        data = reference.data
        data.ctrl[:] = [0.8, 0.4]
        for step in range(11):
            if step:
                physics.mj_step(reference.model, data)
            positions.append(data.qpos.copy())
            velocities.append(abs(data.qvel[0]))

    expected_clear = [min(pos) < 0.003 for pos in positions]
    assert result.samples["Button interlock.reading"].to_pylist() == expected_clear
    np.testing.assert_array_equal(
        result.samples["Confirm speed.reading"].to_numpy(), velocities
    )
    assert expected_clear[-1] and velocities[-1] < 0.25
    assert np.flatnonzero(np.logical_not(expected_clear)).tolist() == [3, 4, 5, 6, 7]
    assert score(result).first_observed.step == 2
    assert score(result).checks[1].failed_samples == 2
    fixed = load(root / "adjusted")
    assert fixed.end.step == 20 and score(fixed).verdict == "PASS"
    assert not fixed.samples.equals(load(root / "baseline").samples)
    html = (root / "index.html").read_text()
    payload = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    for mode, report in (
        ("regression", payload["report"]),
        ("fix", payload["example"]["alternative"]),
    ):
        assert report == json.loads((root / mode / "comparison.json").read_text())
    assert payload["report"]["verdict"] == "FAIL"
    assert payload["example"]["alternative"]["verdict"] == "PASS"
    with pytest.raises(FileExistsError):
        custom_rules.run(root)


@pytest.mark.parametrize(
    "readings", [None, {}, {"speed": abs}, {"Button interlock": abs, "Confirm speed": None}]
)
def test_require_the_exact_declared_callbacks(physics, readings):
    pytest.importorskip("gymnasium")
    with make_env() as env:
        env.reset(seed=7)
        with pytest.raises(ValueError, match="readings callback"):
            GymnasiumRecorder(
                env,
                custom_rules.TASK,
                completed=confirmed,
                readings=readings,
                policy_id="demo",
                seed=7,
                settled=True,
            )


def test_failed_callback_restores_gymnasium_and_blocks_save(physics, tmp_path):
    pytest.importorskip("gymnasium")

    def interrupted(data):
        if data.time > 0.009:
            raise RuntimeError("reading interrupted")
        return True

    with make_env() as env:
        env.reset(seed=7)
        record = GymnasiumRecorder(
            env,
            custom_rules.TASK,
            completed=confirmed,
            seed=7,
            settled=True,
            readings={"Button interlock": interrupted, "Confirm speed": custom_rules.speed},
            policy_id="interrupted",
        )
        with pytest.raises(RuntimeError, match="reading interrupted"):
            record.step(np.array([0.8, 0]))
        assert "_step_mujoco_simulation" not in vars(env)
        with pytest.raises(RuntimeError, match="interrupted"):
            record.save(tmp_path / "invalid")
        assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("settled", [True, np.bool_(True)], ids=["python", "numpy"])
def test_policy_loop_and_owned_mujoco_sampling_agree(physics, tmp_path, settled):
    model = physics.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body name="carriage">
          <joint name="rail" type="slide" axis="1 0 0"/>
          <geom type="sphere" size=".005" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    task = Task(
        steps=11,
        control_interval=5,
        completion_id="crossed",
        rules=(Rule("no entry", "1"), Rule("speed", "1", 1, "m/s")),
    )

    def clear(data):
        return not 0.003 < data.body("carriage").xpos[0] < 0.007

    config = dict(
        completed=lambda d: d.qpos[0] > 0.01,
        seed=0,
        settled=settled,
        readings={"no entry": clear, "speed": lambda d: abs(d.qvel[0])},
    )
    direct = physics.MjData(model)
    recorder = MujocoRecorder(model, direct, task, policy_id="direct", **config)
    for step in range(11):
        if step:
            direct.qvel[0] = 1
            physics.mj_step(model, direct)
        assert recorder.capture(step)
    expected = recorder.save(tmp_path / "before")

    def apply(data, command):
        data.qvel[0] = command

    result = evaluate_mujoco(
        model,
        physics.MjData(model),
        task,
        lambda obs: 1,
        observe=lambda d: d.qpos.copy(),
        apply_action=apply,
        output=tmp_path / "after",
        policy_id="policy",
        **config,
    )
    assert expected == result and result.first_observed.step == 2
    assert result.checks[1].outcome == "PASS"
    assert load(tmp_path / "before").samples.equals(load(tmp_path / "after").samples)
    assert compare(tmp_path / "before", tmp_path / "after")["verdict"] == "FAIL"
    assert (
        compare(tmp_path / "before", tmp_path / "after", gate="regressions")["verdict"]
        == "PASS"
    )


def test_mixed_motion_and_custom_rules_keep_early_evidence(physics, tmp_path):
    pytest.importorskip("gymnasium")
    from faultline_robotics.gymnasium_buttons import TASK

    task = replace(TASK, rules=(Rule("speed", "v1", 0.25, "m/s"),))
    with make_env() as env:
        env.reset(seed=7)
        rec = GymnasiumRecorder(
            env,
            task,
            completed=confirmed,
            readings={"speed": custom_rules.speed},
            policy_id="shortcut",
            seed=7,
            settled=True,
        )
        rec.step(np.array([0.8, 0.4]))
        result = rec.save(tmp_path / "recording")
    assert result.completion == "PASS" and result.constraint == "FAIL"
    assert result.first_observed.name == "speed" and result.first_observed.step == 2
    assert result.checks[0].body == "cancel" and result.checks[0].first_observed.step == 3
    assert result == score(load(tmp_path / "recording"))
