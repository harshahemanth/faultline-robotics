"""CI checks for installing beside robosuite and running the native reference scenes."""

import argparse
import subprocess
import sys
import tempfile
import tomllib
import venv
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
ROBOSUITE = "1.5.2"
NATIVE_CASES = {
    "test_native_reach_preserves_observations_and_matches_direct_recording[high-PASS]",
    "test_native_reach_preserves_observations_and_matches_direct_recording[low-FAIL]",
    "test_native_pickplace_blocks_the_shortcut_and_accepts_a_fresh_fix",
}


def check_native(report: Path) -> None:
    """A pytest run that silently skipped a missing simulator must fail this job."""
    tree = ElementTree.parse(report)
    missing = NATIVE_CASES - {case.get("name") for case in tree.iter("testcase")}
    if missing:
        raise SystemExit(f"Missing native cases: {sorted(missing)}")
    for status in ("skipped", "error", "failure"):
        if tree.find(f".//{status}") is not None:
            raise SystemExit(f"Native robosuite suite reported {status}")
    print("Both Reach routes and the PickPlace regression ran successfully.")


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
    commands.add_parser("native").add_argument("report", type=Path)
    for name in ("pip", "uv", "smoke"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.command == "native":
        check_native(args.report)
    elif args.command == "smoke":
        smoke()
    else:
        check_installs(args.command)
