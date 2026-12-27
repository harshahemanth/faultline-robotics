"""Offline checks for dependency metadata and hosted simulator jobs."""

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def requirements_for(python):
    environment = {"python_version": python, "python_full_version": f"{python}.0"}
    active = {}
    for requirement in map(Requirement, PROJECT["dependencies"]):
        if requirement.marker is None or requirement.marker.evaluate(environment):
            assert requirement.name not in active
            active[requirement.name] = requirement.specifier
    return active["numpy"], active["pyarrow"]


@pytest.mark.parametrize("python", ["3.11", "3.12"])
def test_numpy_126_can_never_resolve_to_arrow_26_or_27(python):
    numpy, arrow = requirements_for(python)
    assert "1.25.2" not in numpy and "1.26.4" in numpy and "2.3.5" in numpy
    assert "15.0.2" not in arrow and "16.0.0" in arrow and "25.0.1" in arrow
    assert "26.0.0" not in arrow and "26.0.1" not in arrow and "27.0.0" not in arrow


@pytest.mark.parametrize("python", ["3.13", "3.14"])
def test_newer_python_can_resolve_current_arrow_with_numpy_2(python):
    numpy, arrow = requirements_for(python)
    assert "1.26.4" not in numpy and "2.0.2" not in numpy and "2.1.0" in numpy
    assert "16.0.0" in arrow and "27.0.0" in arrow


def test_archive_check_rejects_missing_or_relaxed_markers(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_distribution import check_requirements

    headers = [f"Requires-Dist: {line}\n".encode() for line in PROJECT["dependencies"]]
    metadata = b"".join(headers)
    check_requirements(metadata)
    for broken in (b"".join(headers[1:]), metadata.replace(b",<26", b"")):
        with pytest.raises(AssertionError, match="runtime requirements"):
            check_requirements(broken)


def test_install_check_selects_the_scoring_example_by_heading(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_distribution import python_example

    example = python_example(ROOT / "docs/rules.md", "Use your simulator")
    exec(example, {})
    assert capsys.readouterr().out.strip() == "PASS FAIL 2"


@pytest.mark.parametrize("count", [0, 2])
def test_install_check_rejects_missing_or_ambiguous_examples(tmp_path, monkeypatch, count):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_distribution import python_example

    guide = tmp_path / "guide.md"
    block = "```python\nprint('example')\n```\n"
    guide.write_text("## Scoring\n" + block * count + "### Other\n" + block)
    with pytest.raises(AssertionError, match="one Python example"):
        python_example(guide, "Scoring")


@pytest.fixture
def compatibility(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_robosuite_install

    return check_robosuite_install


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_install_check_uses_fresh_envs_and_separate_transactions(
    compatibility, monkeypatch, installer
):
    environments = []
    calls = []

    def create(path, *, with_pip):
        assert with_pip
        environments.append(path)

    def run(args, *, cwd, check):
        assert check
        if "wheel" in args:
            (cwd / "faultline_robotics-test.whl").touch()
        else:
            calls.append((cwd, args))

    # Never invoke an installer or create a real environment from the unit tests.
    monkeypatch.setattr(compatibility, "venv", SimpleNamespace(create=create))
    monkeypatch.setattr(compatibility, "subprocess", SimpleNamespace(run=run))
    compatibility.check_installs(installer)
    assert len(set(environments)) == 2 and len(calls) == 8
    suite, wheel = "robosuite==1.5.2", "faultline_robotics-test.whl"
    for index, expected in enumerate([(suite, wheel), (wheel, suite)]):
        env = environments[index]
        python = env / "bin" / "python"
        commands = [args for cwd, args in calls if cwd == env.parent]
        first, second, check, smoke = commands
        assert (Path(first[-1]).name, Path(second[-1]).name) == expected
        for command in (first, second):
            assert "install" in command and python in command
            assert (command[0] == "uv") == (installer == "uv")
        assert check == [python, "-I", "-m", "pip", "check"]
        assert smoke == [python, "-I", compatibility.SCRIPT, "smoke"]


def test_smoke_exercises_real_parquet_io(tmp_path, monkeypatch, compatibility):
    monkeypatch.chdir(tmp_path)
    compatibility.check_roundtrip()


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_native

    return check_native


def test_simulator_matrix_has_a_guard_for_every_stack(native):
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    job = workflow["jobs"]["simulator-native"]
    entries = job["strategy"]["matrix"]["include"]
    profiles = {row["suite"]: row for row in entries}
    assert len(entries) == 5 and profiles.keys() == native.CASES.keys()
    for row in entries:
        assert all((ROOT / test).is_file() for test in row["tests"].split())
    for version in ("1.4.0", "1.5.2"):
        row = profiles[f"robosuite-{version}"]
        assert row["extra"] == "sim" and "mujoco==3.3.7" in row["packages"].split()
        assert "tests/test_pickplace.py" in row["tests"].split()
    resolved = profiles["robosuite-1.5.2-resolved"]
    assert resolved["control"] == "resolved" and resolved["extra"] == "sim"
    assert resolved["packages"] == "robosuite==1.5.2"
    assert profiles["metaworld-3.1.2"]["extra"] == "gymnasium"
    fetch = profiles["fetchpush-1.4.3"]
    assert fetch["extra"] == "fetch" and "mujoco==3.3.7" in fetch["packages"].split()


@pytest.mark.parametrize(
    ("profile", "count"),
    [
        ("robosuite-1.4.0", 3),
        ("robosuite-1.5.2", 5),
        ("robosuite-1.5.2-resolved", 4),
        ("metaworld-3.1.2", 7),
        ("fetchpush-1.4.3", 4),
    ],
)
@pytest.mark.parametrize("problem", ["missing", "skipped", "error", "failure"])
def test_native_check_requires_every_run(tmp_path, native, profile, count, problem):
    suite = ElementTree.Element("testsuite")
    assert len(native.CASES[profile]) == count
    for name in native.CASES[profile]:
        case = ElementTree.SubElement(suite, "testcase", name=name)
    report = tmp_path / "native.xml"
    ElementTree.ElementTree(suite).write(report)
    native.check_native(profile, report)
    if problem == "missing":
        suite.remove(case)
    else:
        ElementTree.SubElement(case, problem)
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(SystemExit, match=problem):
        native.check_native(profile, report)


def test_panda_exception_requires_the_exact_upstream_hinge_mismatch(compatibility):
    # The affected enum converts to 3 but reports inequality to NumPy's int32(3).
    class Hinge:
        def __int__(self):
            return 3

        def __eq__(self, other):
            return False

    joint = SimpleNamespace(mjJNT_HINGE=Hinge(), mjJNT_SLIDE=2)
    simulator = SimpleNamespace(__version__="3.17.0", mjtJoint=joint)
    origin = SimpleNamespace(
        f_globals={"__name__": "robosuite.utils.binding_utils"},
        f_code=SimpleNamespace(co_name="get_joint_qpos_addr"),
        f_locals={"name": "robot0_joint1", "joint_type": np.int32(3)},
    )
    error = SimpleNamespace(__traceback__=SimpleNamespace(tb_next=None, tb_frame=origin))
    assert compatibility.joint_lookup_mismatch(error, simulator)
    simulator.__version__ = "3.3.7"
    assert not compatibility.joint_lookup_mismatch(error, simulator)
    simulator.__version__ = "3.17.0"
    origin.f_locals["name"] = "other_joint"
    assert not compatibility.joint_lookup_mismatch(error, simulator)
    origin.f_locals["name"] = "robot0_joint1"
    joint.mjJNT_HINGE = 3
    assert not compatibility.joint_lookup_mismatch(error, simulator)


def test_panda_probe_limits_the_exception_to_both_modes_of_the_resolved_job(
    tmp_path, monkeypatch, compatibility
):
    modes = []
    output = tmp_path / "output"
    summary = tmp_path / "summary"

    def make(scene, **kwargs):
        modes.append(kwargs.get("lite_physics", True))
        raise AssertionError("constructor failure")

    monkeypatch.delitem(sys.modules, "faultline_robotics", raising=False)
    simulator = SimpleNamespace(__version__="3.17.0")
    monkeypatch.setitem(sys.modules, "mujoco", simulator)
    monkeypatch.setitem(
        sys.modules, "robosuite", SimpleNamespace(__version__="1.5.2", make=make)
    )
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    with pytest.raises(AssertionError, match="constructor failure"):
        compatibility.panda("resolved")

    monkeypatch.setattr(compatibility, "joint_lookup_mismatch", lambda *_: True)
    simulator.__version__ = "3.3.7"
    with pytest.raises(AssertionError, match="constructor failure"):
        compatibility.panda("reference")
    assert not output.exists() and not summary.exists()

    simulator.__version__ = "3.17.0"
    # A working classic loop combined with a broken default loop must fail CI.
    data = SimpleNamespace(time=0.0)
    classic = SimpleNamespace(
        lite_physics=False,
        reset=lambda: None,
        step=lambda action: setattr(data, "time", 0.05),
        action_dim=7,
        sim=SimpleNamespace(data=data),
        close=lambda: None,
    )
    suite = sys.modules["robosuite"]
    suite.make = lambda *a, **kw: make(*a, **kw) if kw.get("lite_physics", True) else classic
    with pytest.raises(SystemExit, match="mode-specific"):
        compatibility.panda("resolved")
    assert not output.exists() and not summary.exists()
    suite.make = make
    modes.clear()
    compatibility.panda("resolved")
    assert modes == [True, False]
    assert output.read_text() == "upstream_blocked=true\n"
    assert "No native recorder coverage" in summary.read_text()
