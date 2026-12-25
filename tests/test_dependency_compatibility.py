"""Offline checks for the dependency metadata and hosted robosuite jobs."""

import tomllib
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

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


@pytest.mark.parametrize("problem", ["missing", "skipped", "error", "failure"])
def test_native_check_requires_all_three_reference_runs(tmp_path, compatibility, problem):
    suite = ElementTree.Element("testsuite")
    for name in compatibility.NATIVE_CASES:
        case = ElementTree.SubElement(suite, "testcase", name=name)
    report = tmp_path / "native.xml"
    ElementTree.ElementTree(suite).write(report)
    compatibility.check_native(report)
    if problem == "missing":
        suite.remove(case)
    else:
        ElementTree.SubElement(case, problem)
    ElementTree.ElementTree(suite).write(report)
    with pytest.raises(SystemExit, match="native cases|Native robosuite"):
        compatibility.check_native(report)
