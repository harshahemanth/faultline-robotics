"""Check robosuite installation order and standalone Panda compatibility in CI."""

import argparse
import os
import subprocess
import sys
import tempfile
import tomllib
import venv
from importlib.metadata import version
from pathlib import Path

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
ROBOSUITE = "1.5.2"


def joint_lookup_mismatch(error: AssertionError, mj) -> bool:
    """Identify one upstream 3.17.0 enum mismatch, never a recorder failure."""
    import numpy as np

    trace = error.__traceback__
    if mj.__version__ != "3.17.0" or trace is None:
        return False
    while trace.tb_next:
        trace = trace.tb_next
    origin = trace.tb_frame
    if (
        origin.f_globals.get("__name__") != "robosuite.utils.binding_utils"
        or origin.f_code.co_name != "get_joint_qpos_addr"
        or origin.f_locals.get("name") != "robot0_joint1"
    ):
        return False
    joint = origin.f_locals.get("joint_type")
    hinge = mj.mjtJoint.mjJNT_HINGE
    return (
        isinstance(joint, np.int32)
        and int(joint) == int(hinge)
        and joint not in (hinge, mj.mjtJoint.mjJNT_SLIDE)
    )


def panda(control: str) -> None:
    """Test construction, reset and a full control interval without Faultline."""
    import mujoco as mj
    import numpy as np
    import robosuite

    assert "faultline_robotics" not in sys.modules
    assert robosuite.__version__ == ROBOSUITE
    if control == "reference":
        assert mj.__version__ == "3.3.7"
    print(f"robosuite {ROBOSUITE}, MuJoCo {mj.__version__}, NumPy {np.__version__}", flush=True)
    blocked = []
    for mode, options in (("default", {}), ("classic", {"lite_physics": False})):
        try:
            env = robosuite.make(
                "Lift",
                robots="Panda",
                control_freq=20,
                initialization_noise=None,
                hard_reset=False,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                seed=7,
                **options,
            )
        except AssertionError as error:
            if control != "resolved" or not joint_lookup_mismatch(error, mj):
                raise
            blocked.append(mode)
            continue
        try:
            assert env.lite_physics is (mode == "default")
            env.reset()
            start = env.sim.data.time
            env.step(np.zeros(env.action_dim))
            np.testing.assert_allclose(env.sim.data.time - start, 0.05, rtol=0, atol=1e-10)
            print(f"Panda Lift {mode} initialized, reset and advanced 50 ms.")
        finally:
            env.close()
    assert "faultline_robotics" not in sys.modules
    if blocked:
        if len(blocked) != 2:
            raise SystemExit(f"Unexpected mode-specific Panda failure: {blocked}")
        message = (
            "robosuite 1.5.2 failed to construct Panda in both modes on MuJoCo 3.17.0 "
            "before importing Faultline (hinge lookup in get_joint_qpos_addr). "
            "No native recorder coverage for this combination. See the MuJoCo 3.3.7 job."
        )
        if "GITHUB_OUTPUT" not in os.environ:
            raise SystemExit(message)
        print(f"::warning::{message}")
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
            print(f"**Upstream incompatibility** — {message}", file=summary)
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            print("upstream_blocked=true", file=output)


def smoke() -> None:
    """Run inside the fresh environment, with the checkout off the import path."""
    packages = ("faultline-robotics", "robosuite", "numpy", "pyarrow")
    print(", ".join(f"{name} {version(name)}" for name in packages), flush=True)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert version("faultline-robotics") == project["version"]
    assert version("robosuite") == ROBOSUITE
    assert version("numpy").startswith("1.26.")
    assert int(version("pyarrow").split(".")[0]) < 26

    check_roundtrip()


def check_roundtrip() -> None:
    # pip check alone misses PyArrow's import-time NumPy version check.
    from faultline_robotics import load, score
    from faultline_robotics.demo import paired_demo

    output = Path("faultline-demo")
    result = paired_demo(output)
    assert result == 0
    event = score(load(output / "before")).first_observed
    assert event is not None and event.step == 42
    assert score(load(output / "after")).verdict == "PASS"


def check_order(installer: str, work: Path, first: str, second: str) -> None:
    print(f"Checking {installer} with {first} then {second}", flush=True)
    work.mkdir()
    venv.create(work / "env", with_pip=True)
    python = work / "env" / "bin" / "python"
    pip = [python, "-I", "-m", "pip"]
    install = (
        [*pip, "install"]
        if installer == "pip"
        else ["uv", "pip", "install", "--python", python]
    )
    # Two separate resolutions reproduce adding a package to an existing environment.
    for package in (first, second):
        subprocess.run([*install, package], cwd=work, check=True)
    subprocess.run([*pip, "check"], cwd=work, check=True)
    subprocess.run([python, "-I", SCRIPT, "smoke"], cwd=work, check=True)


def check_installs(installer: str) -> None:
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        subprocess.run(
            [sys.executable, "-I", "-m", "pip", "wheel", "--no-deps", "-w", folder, ROOT],
            cwd=folder,
            check=True,
        )
        (wheel,) = folder.glob("faultline_robotics-*.whl")
        suite = f"robosuite=={ROBOSUITE}"
        check_order(installer, folder / "suite-first", suite, str(wheel))
        check_order(installer, folder / "faultline-first", str(wheel), suite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("panda").add_argument("control", choices=("reference", "resolved"))
    for name in ("pip", "uv", "smoke"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.command == "panda":
        panda(args.control)
    elif args.command == "smoke":
        smoke()
    else:
        check_installs(args.command)
