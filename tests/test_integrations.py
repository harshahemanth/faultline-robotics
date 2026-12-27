import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from faultline_robotics import (
    Context,
    LeRobotPolicy,
    MujocoRecorder,
    Recorder,
    Scenario,
    capture_isaac,
    compare,
    evaluate_mujoco,
    load,
    score,
)
from faultline_robotics.cli import main
from faultline_robotics.panda import make_panda
from faultline_robotics.sweep import run_sweep, validate


def test_policy_processors_and_reset():
    calls = []

    class Policy:
        def reset(self):
            calls.append("reset")

        def select_action(self, obs):
            calls.append(obs)
            return obs * 3

    class Preprocess:
        def reset(self):
            calls.append("reset processor")

        def __call__(self, obs):
            return obs + 2

    policy = LeRobotPolicy(
        Policy(), preprocess=Preprocess(), postprocess=lambda action: action - 1
    )
    policy.reset()
    assert policy(4) == 17
    assert calls == ["reset", "reset processor", 6]


@pytest.mark.parametrize("width", [7, 13])
@pytest.mark.parametrize("order", ["wxyz", "xyzw"])
def test_batched_isaac_capture_is_a_copy(width, order):
    recorder = Recorder(
        Scenario(steps=3, goal=(0, 0, 0), hold_steps=1), settled=True, source="isaac-test"
    )
    root = np.zeros((2, width))
    root[0, :] = np.nan
    root[1, 3 if order == "wxyz" else 6] = 1
    other = root.copy()

    class Tensor:
        def __init__(self, a):
            self.a = a

        def __getitem__(self, n):
            return Tensor(self.a[n])

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    for i in range(3):
        other[1, 0] = 0.015 if i == 1 else 0
        capture_isaac(
            recorder,
            i,
            target_state=root,
            neighbor_state=Tensor(other),
            released=True,
            env_index=1,
            quaternion_order=order,
        )
    other[:, :] = 0
    trace = recorder.finish()
    assert trace.samples["neighbor_qw"].to_pylist() == [1, 1, 1]
    result = score(trace)
    assert result.completion == "PASS" and result.constraint == "FAIL"
    assert result.first_observed.step == 1


@pytest.mark.parametrize(
    ("shape", "index", "order"),
    [
        ((1, 13), -1, "wxyz"),
        ((1, 13), 0, "invalid"),
        ((1, 7), 1, "xyzw"),
        ((1, 6), 0, "wxyz"),
        ((13,), 0, "wxyz"),
    ],
)
def test_isaac_rejects_wrong_shape_or_order(shape, index, order):
    state = np.ones(shape)
    with pytest.raises(ValueError):
        capture_isaac(
            None,
            0,
            target_state=state,
            neighbor_state=state,
            released=True,
            env_index=index,
            quaternion_order=order,
        )


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("policy", ""),
        ("start", "   "),
        ("version", 123),
        ("scene", "a" * 257),
        ("seed", -1),
        ("seed", False),
    ],
)
def test_invalid_context(field, bad):
    ctx = Context("engine", "v1", "cpu", "scene", "start", 0, "policy")
    with pytest.raises(ValueError):
        replace(ctx, **{field: bad})


def test_mujoco_example(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from mujoco_pair import run

    run(tmp_path)
    output = capsys.readouterr().out
    assert output.index("Gate FAIL") < output.index("Gate PASS")
    shortcut = compare(tmp_path / "detour", tmp_path / "straight")
    assert json.loads((tmp_path / "regression/comparison.json").read_text()) == shortcut
    assert shortcut["verdict"] == "FAIL" and shortcut["counts"]["regressed"] == 1
    assert shortcut["cases"][0]["candidate"]["first_observed"]["step"] == 301
    result = compare(tmp_path / "straight", tmp_path / "detour")
    assert json.loads((tmp_path / "report" / "comparison.json").read_text()) == result
    assert result["verdict"] == "PASS" and result["counts"]["improved"] == 1
    assert result["cases"][0]["baseline"]["first_observed"]["step"] == 301
    assert result["cases"][0]["identity"]["family"] == "recording"
    with pytest.raises(FileExistsError):
        run(tmp_path)


def test_init_is_editable_without_mujoco_and_never_overwrites(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("faultline_robotics.cli.find_spec", lambda name: None)
    assert main(["init"]) == 0
    assert "faultline-robotics[sim]" in capsys.readouterr().out
    script = tmp_path / "mujoco_pair.py"
    assert "mj.mj_step(model, data)" in script.read_text()
    script.write_text("# local edits")
    assert main(["init"]) == 2
    assert "already exists" in capsys.readouterr().err
    assert script.read_text() == "# local edits"
    assert main(["init", "my task.py"]) == 0
    assert "python 'my task.py' runs/route" in capsys.readouterr().out


def test_init_robosuite_needs_no_simulator_and_preserves_edits(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "robosuite", None)
    assert main(["init", "--example", "robosuite"]) == 0
    output = capsys.readouterr().out
    assert "robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7" in output
    assert "Expect exit 1" in output
    assert "Run python robosuite_reach.py runs/robosuite" in output
    script = tmp_path / "robosuite_reach.py"
    assert "recording.step(action)" in script.read_text()
    monkeypatch.setattr(sys, "argv", [str(script), "runs/robosuite"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 2 and "robosuite 1.4.0" in capsys.readouterr().err
    assert not (tmp_path / "runs/robosuite").exists()
    script.write_text("# user edits")
    assert main(["init", "--example", "robosuite"]) == 2
    assert script.read_text() == "# user edits"


def test_panda_setup_rejects_unsupported_modes_before_creating_a_scene(monkeypatch):
    suite = SimpleNamespace(__version__="1.4.0")
    monkeypatch.setitem(sys.modules, "robosuite", suite)
    with pytest.raises(ValueError, match="Split physics"):
        make_panda("Lift", horizon=10, seed=7, lite_physics=True)
    suite.__version__ = "2.0.0"
    with pytest.raises(ValueError, match="Unknown Panda configuration"):
        make_panda("Lift", horizon=10, seed=7)


@pytest.mark.parametrize("version, hint", [("3.17.0", True), ("3.3.7", False)])
def test_panda_setup_preserves_upstream_assertions(monkeypatch, version, hint):
    def make(scene, **kwargs):
        assert "lite_physics" not in kwargs and kwargs["seed"] == 7
        raise AssertionError("upstream assertion")

    monkeypatch.setitem(
        sys.modules, "robosuite", SimpleNamespace(__version__="1.5.2", make=make)
    )
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(__version__=version))
    with pytest.raises(AssertionError, match="upstream assertion") as failure:
        make_panda("Lift", horizon=10, seed=7)
    notes = getattr(failure.value, "__notes__", [])
    assert any("mujoco==3.3.7" in note for note in notes) is hint


@pytest.fixture
def moving_body():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".002" gravity="0 0 0"/>
      <worldbody>
        <body name="box"><freejoint/><geom type="sphere" size=".02"/></body>
        <body name="glass" pos="1 0 0"/>
      </worldbody>
    </mujoco>""")
    scenario = Scenario(
        steps=4, hold_steps=1, goal=(0.006, 0, 0), target="box", neighbor="glass"
    )
    return model, mj.MjData(model), scenario


def test_external_loop_refreshes_poses_before_reading_release(moving_body, tmp_path):
    import mujoco as mj

    model, data, scenario = moving_body
    recorder = MujocoRecorder(
        model,
        data,
        scenario,
        policy_id="push",
        seed=10,
        settled=True,
        released=lambda d: bool(d.body("box").xpos[0] > 0.005),
    )
    assert recorder.capture(0)
    data.qvel[0] = 1
    for step in range(1, 4):
        mj.mj_step(model, data)
        assert recorder.capture(step)

    path = tmp_path / "episode"
    assert recorder.save(path).verdict == "PASS"
    trace = load(path)
    assert trace.samples["released"].to_pylist() == [False, False, False, True]
    assert trace.samples["target_x"].to_pylist() == pytest.approx([0, 0.002, 0.004, 0.006])
    assert json.loads((path / "context.json").read_text())["seed"] == 10


def test_external_loop_latches_a_clock_error(moving_body, tmp_path):
    import mujoco as mj

    model, data, scenario = moving_body
    recorder = MujocoRecorder(
        model, data, scenario, policy_id="test", seed=0, settled=True, released=lambda _: True
    )
    assert recorder.capture(0)
    mj.mj_step(model, data, nstep=2)
    assert not recorder.capture(1)
    assert not recorder.capture(2)
    assert recorder.save(tmp_path / "gap").verdict == "INSUFFICIENT_DATA"
    assert load(tmp_path / "gap").samples.num_rows == 1


def test_external_loop_rejects_data_from_another_model(moving_body):
    import mujoco as mj

    model, _, scenario = moving_body
    other = mj.MjData(mj.MjModel.from_xml_string("<mujoco/>"))
    with pytest.raises(ValueError, match="MjData"):
        MujocoRecorder(
            model,
            other,
            scenario,
            policy_id="test",
            seed=0,
            settled=True,
            released=lambda _: True,
        )


@pytest.mark.parametrize("role", ["target", "neighbor"])
def test_external_loop_rejects_missing_body_at_setup(moving_body, role):
    model, data, scenario = moving_body
    with pytest.raises(ValueError, match=f"{role} body 'missing'"):
        MujocoRecorder(
            model,
            data,
            replace(scenario, **{role: "missing"}),
            policy_id="test",
            seed=0,
            settled=True,
            released=lambda _: True,
        )


@pytest.mark.parametrize(
    "mode", ["normal", "extra_step", "unsettled", "different_dt", "warning"]
)
def test_mujoco_adapter_clock_and_hold(tmp_path, mode):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".002" gravity="0 0 0"/>
      <worldbody>
        <body name="target" pos="1 0 0"/>
        <body name="neighbor"><freejoint/><geom type="sphere" size=".02"/></body>
      </worldbody>
    </mujoco>""")
    data = mj.MjData(model)
    initial = Scenario(
        steps=21, goal=(1, 0, 0), control_interval=5, hold_steps=5, max_displacement=0.011
    )
    calls = []

    def apply(data, action):
        data.qvel[0] = action
        if mode == "extra_step":
            mj.mj_step(model, data)
        if mode == "warning":
            data.warning[0].number = 1

    class Velocity:
        def reset(self):
            calls.append("reset")

        def __call__(self, t):
            calls.append(t)
            return 1

    def run(scenario):
        return evaluate_mujoco(
            model,
            data,
            scenario,
            Velocity(),
            observe=lambda d: d.time,
            apply_action=apply,
            released=lambda d: True,
            policy_id="A",
            output=tmp_path / "trial",
            seed=2,
            settled=mode != "unsettled",
        )

    if mode == "different_dt":
        with pytest.raises(ValueError, match="timestep"):
            run(replace(initial, dt=0.003))
        return
    result = run(initial)
    assert result == score(load(tmp_path / "trial"))
    if mode == "normal":
        assert result.first_observed.step == 6
        assert calls[0] == "reset"
        assert calls[1:] == pytest.approx([0, 0.01, 0.02, 0.03])
        assert result.completion == "PASS"
    else:
        assert result.verdict == "INSUFFICIENT_DATA"


def test_sweep_keeps_comparison_operator_readable_in_terminal(tmp_path, capsys):
    pytest.importorskip("mujoco")
    out = tmp_path / "sweep"
    assert main(["sweep", "clean", "bump", str(out), "--trials", "1"]) == 1
    console = capsys.readouterr().out
    assert " mm > 10.000 mm" in console and "&gt;" not in console
    assert " mm &gt; 10.000 mm" in (out / "report" / "summary.md").read_text()


def test_sweep_paired_starts_seed_and_export(tmp_path, capsys):
    pytest.importorskip("mujoco")
    from faultline_robotics.regression import export_test, rerun

    out = tmp_path / "run"
    assert main(["sweep", "clean", "bump", str(out), "--trials", "4", "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["paired"] == 4
    assert len({r["identity"]["start"] for r in data["cases"]}) == 4
    assert data["counts"]["regressed"] > 0
    assert (out / "report" / "index.html").exists()
    a, b = run_sweep("clean", "bump", tmp_path / "again", trials=4, seed=0)
    assert compare(a, b)["cases"] == data["cases"]
    other, _ = run_sweep("clean", "bump", tmp_path / "other", trials=4, seed=42)
    assert compare(a, other)["paired"] == 0
    test = tmp_path / "test"
    export_test(b / "trial-0001", test)
    assert score(rerun(test, controller="clean")).verdict == "PASS"
    with pytest.raises(FileExistsError):
        run_sweep("clean", "bump", out)


@pytest.mark.parametrize(
    ("baseline", "trials", "seed"),
    [
        ("custom", 1, 0),
        ("clean", 0, 0),
        ("clean", 1001, 0),
        ("clean", True, 0),
        ("bump", 2, 2**32),
    ],
)
def test_invalid_sweep(baseline, trials, seed):
    with pytest.raises(ValueError):
        validate(baseline, "clean", trials, seed)
