"""Validate the release files and run each installed demo outside the checkout."""

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
import zipfile
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
VERSION = PROJECT["version"]
PACKAGE = "faultline_robotics"
DIST = "faultline-robotics"
COMPARISONS = (
    ("faultline-demo/after", "faultline-demo/before", "runs/regression", 1, 42),
    ("faultline-demo/before", "faultline-demo/after", "runs/fixed", 0, 42),
    ("runs/route/detour", "runs/route/straight", "runs/shortcut", 1, 301),
)


def check_requirements(metadata: bytes) -> None:
    """Both published formats must retain every NumPy and PyArrow version marker."""
    expected = {Requirement(line) for line in PROJECT["dependencies"]}
    names = {r.name for r in expected}
    headers = BytesParser().parsebytes(metadata).get_all("Requires-Dist", [])
    actual = {req for line in headers if (req := Requirement(line)).name in names}
    assert actual == expected, f"Unexpected runtime requirements: {actual ^ expected}"


def check_archives(wheel: Path, source: Path) -> None:
    """Keep the source archive reproducible from the checkout and the wheel self-contained."""
    stem = f"{PACKAGE}-{VERSION}"
    runtime = ROOT / "src" / PACKAGE
    payload = {
        path.relative_to(ROOT / "src").as_posix(): path.read_bytes()
        for pattern in ("*.py", "py.typed", "web/*.css", "web/*.html", "web/*.js", "web/*.svg")
        for path in runtime.glob(pattern)
    }
    with zipfile.ZipFile(wheel) as archive:
        info = f"{stem}.dist-info/"
        files = {name for name in archive.namelist() if not name.startswith(info)}
        assert files == payload.keys(), files ^ payload.keys()
        for name, content in payload.items():
            assert archive.read(name) == content, name
        assert archive.read(info + "licenses/LICENSE") == (ROOT / "LICENSE").read_bytes()
        raw = archive.read(info + "METADATA")
        check_requirements(raw)
        metadata = BytesParser().parsebytes(raw)
        assert metadata["Name"] == DIST and metadata["Version"] == VERSION
        assert metadata["Requires-Python"] == PROJECT["requires-python"]
        assert metadata["License-Expression"] == PROJECT["license"]
        assert metadata["Description-Content-Type"].startswith("text/markdown")
        assert (
            set(metadata.get_all("Provides-Extra")) == PROJECT["optional-dependencies"].keys()
        )
        assert f"{DIST}=={VERSION}" in raw.decode().split("\n\n", 1)[1]

    with tarfile.open(source) as archive:
        check_requirements(archive.extractfile(f"{stem}/PKG-INFO").read())
        allowed = {
            "LICENSE",
            "PYPI.md",
            "README.md",
            "MANIFEST.in",
            "pyproject.toml",
            "setup.cfg",
            "setup.py",
            "PKG-INFO",
        }
        for item in archive:
            assert (item.uid, item.gid, item.uname, item.gname) == (0, 0, "", ""), (
                f"Unexpected ownership metadata in {item.name}"
            )
            assert item.isfile() or item.isdir(), item.name
            if item.isdir():
                continue
            name = item.name.removeprefix(stem + "/")
            assert name != item.name and ".." not in name.split("/"), item.name
            assert (
                name in allowed
                or name.startswith(f"src/{PACKAGE}.egg-info/")
                or name.removeprefix("src/") in payload
            ), name
        for name in (
            *("src/" + path for path in payload),
            "PYPI.md",
            "LICENSE",
            "pyproject.toml",
            "setup.py",
        ):
            assert archive.extractfile(f"{stem}/{name}").read() == (ROOT / name).read_bytes(), (
                name
            )


def python_example(path: Path, heading: str) -> str:
    """Select the one Python example under a named Markdown heading."""
    sections = re.split(r"^#{2,6} ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    matches = [part for part in sections if part.startswith(heading + "\n")]
    assert len(matches) == 1, f"Expected one '{heading}' section in {path}"
    blocks = re.findall(r"^```python\n(.*?)^```$", matches[0], flags=re.MULTILINE | re.DOTALL)
    assert len(blocks) == 1, f"Expected one Python example under '{heading}' in {path}"
    return blocks[0]


def check_install(artifact: Path) -> None:
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        venv.EnvBuilder(with_pip=True).create(folder / "env")
        bindir = folder / "env" / ("Scripts" if os.name == "nt" else "bin")
        python = bindir / "python"
        cli = bindir / DIST
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        work = folder / "empty"
        work.mkdir()

        def run(*args):
            return subprocess.run(
                args, cwd=work, env=env, check=True, text=True, stdout=subprocess.PIPE
            ).stdout.strip()

        run(python, "-I", "-m", "pip", "install", "--disable-pip-version-check", str(artifact))
        run(python, "-I", "-m", "pip", "check")
        assert run(cli, "--version") == f"{DIST} {VERSION}"
        assert run(python, "-I", "-m", PACKAGE, "--version") == f"{DIST} {VERSION}"
        output = run(cli, "demo")
        assert output.index("Gate FAIL") < output.index("Gate PASS")
        print(output)
        for name, filename in (
            ("drawer", "mujoco_drawer.py"),
            ("robosuite", "robosuite_reach.py"),
            ("gymnasium", "gymnasium_buttons.py"),
            ("fetch", "fetch_push.py"),
            ("rules", "custom_rules.py"),
            ("pickplace", "robosuite_pickplace.py"),
            ("follow-up", "mujoco_follow_up.py"),
        ):
            run(cli, "init", "--example", name)
            assert (work / filename).read_bytes() == (
                ROOT / "src" / PACKAGE / filename
            ).read_bytes()
        assert "PickPlace" in run(python, "-I", "robosuite_pickplace.py", "--help")
        assert "Confirm" in run(python, "-I", "gymnasium_buttons.py", "--help")
        assert "FetchPush-v4" in run(python, "-I", "fetch_push.py", "--help")
        assert "interlock" in run(python, "-I", "custom_rules.py", "--help")
        report = work / "faultline-demo" / "report"
        result = json.loads((report / "comparison.json").read_text())
        assert result["verdict"] == "PASS" and result["counts"]["improved"] == 1
        before = result["cases"][0]["baseline"]
        assert before["first_observed"]["step"] == 42 and before["last_mm"] == 0
        assert "faultline.comparison/1" in (report / "index.html").read_text(encoding="utf-8")
        page = (work / "faultline-demo/index.html").read_text(encoding="utf-8")
        data = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
        assert data["report"]["verdict"] == "FAIL"
        assert data["example"]["alternative"] == result
        for name in ("README.md", "PYPI.md"):
            example = python_example(ROOT / name, "Verify the fix")
            assert run(python, "-I", "-c", example) == "FAIL 1 regressed\nPASS 1 improved"
        rules = ROOT / "docs/rules.md"
        for heading in ("Joint speed and position", "Measure contact force"):
            run(python, "-I", "-c", python_example(rules, heading))
        example = python_example(rules, "Use your simulator")
        assert run(python, "-I", "-c", example) == "PASS FAIL 2"
        print(f"Verified {artifact.name}", flush=True)


def quickstart_commands() -> tuple[str, str, str, str]:
    """Run only the documented, reviewed commands. Check the guides for drift."""
    demo = (
        "python3 -m venv .venv\n"
        "source .venv/bin/activate\n"
        f"python -m pip install {DIST}=={VERSION}\n"
        f"{DIST} demo"
    )
    route = (
        f"python -m pip install '{DIST}[sim]=={VERSION}'\n"
        f"{DIST} init\n"
        "python mujoco_pair.py runs/route"
    )
    dashboard = (
        f"python -m pip install '{DIST}[server]=={VERSION}'\n{DIST} serve --root faultline-demo"
    )
    drawer = f"python -m pip install '{DIST}[sim]=={VERSION}'\n{DIST} demo drawer"
    follow = f"{DIST} init --example follow-up\npython mujoco_follow_up.py runs/follow-up"
    panda = (
        f"python -m pip install {DIST}=={VERSION}\n"
        f"{DIST} init --example robosuite\n"
        "python robosuite_reach.py runs/robosuite"
    )
    pickplace = (
        f"python -m pip install {DIST}=={VERSION}\n"
        f"{DIST} init --example pickplace\npython robosuite_pickplace.py runs/pickplace"
    )
    gymnasium = (
        f"python -m pip install '{DIST}[gymnasium]=={VERSION}'\n"
        f"{DIST} init --example gymnasium\npython gymnasium_buttons.py runs/gymnasium"
    )
    rules = (
        f"python -m pip install '{DIST}[gymnasium]=={VERSION}'\n"
        f"{DIST} init --example rules\npython custom_rules.py runs/rules"
    )
    fetch = (
        f"python -m pip install '{DIST}[fetch]=={VERSION}'\n"
        f"{DIST} init --example fetch\npython fetch_push.py runs/fetch"
    )
    reach_install = f"python -m pip install '{DIST}[gymnasium]=={VERSION}' 'metaworld==3.1.2'"
    panda_install = (
        f"python -m pip install '{DIST}[sim]=={VERSION}' 'robosuite==1.5.2' 'mujoco==3.3.7'"
    )
    checks = tuple(
        f"{DIST} compare {baseline} {candidate} --out {output}"
        for baseline, candidate, output, _, _ in COMPARISONS
    )
    for filename, blocks in (
        ("README.md", (demo, gymnasium, fetch, route, drawer, follow, *checks)),
        ("PYPI.md", (demo, gymnasium, fetch, rules, route, dashboard, drawer, follow, *checks)),
        ("docs/rules.md", (rules,)),
        ("docs/follow-up.md", (f"python -m pip install '{DIST}[sim]=={VERSION}'\n{follow}",)),
        ("docs/tasks.md", (drawer,)),
        (
            "docs/integrations.md",
            (route, panda, pickplace, gymnasium, fetch, reach_install, panda_install),
        ),
    ):
        page = (ROOT / filename).read_text(encoding="utf-8")
        for block in blocks:
            assert f"```sh\n{block}\n```" in page, f"Update the quickstart in {filename}"
    return demo, route, drawer, gymnasium


def check_comparisons(work: Path, cli: Path, env: dict[str, str]) -> None:
    """Run the published examples one at a time so expected failures are checked."""
    for baseline, candidate, output, status, step in COMPARISONS:
        run = subprocess.run(
            [cli, "compare", baseline, candidate, "--out", output],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
        )
        assert run.returncode == status and "Gate `all`" in run.stdout, run
        result = json.loads((work / output / "comparison.json").read_text())
        assert result["verdict"] == ("FAIL" if status else "PASS")
        case = result["cases"][0]
        assert case["change"] == ("regressed" if status else "improved")
        assert case["baseline"]["completion"] == case["candidate"]["completion"] == "PASS"
        assert case["candidate" if status else "baseline"]["first_observed"]["step"] == step
        assert (work / output / "index.html").is_file()


def check_gymnasium(work: Path, cli: Path, env: dict[str, str]) -> None:
    """Verify the intentional failure from the installed example and its inverse."""
    runs = work / "runs/gymnasium"
    report = runs / "report"
    result = json.loads((report / "comparison.json").read_text())
    assert result["verdict"] == "FAIL" and result["counts"]["regressed"] == 1
    assert (report / "index.html").is_file()
    case = result["cases"][0]
    for side, step in (("baseline", 20), ("candidate", 10)):
        data = case[side]
        assert data["completion"] == "PASS"
        assert data["planned_samples"] == 31 and data["samples"] == step + 1
        assert data["end"] == {
            "step": step,
            "terminated": True,
            "truncated": False,
            "success": True,
        }
    shortcut = case["candidate"]
    assert shortcut["first_observed"]["step"] == 3
    assert shortcut["first_observed"]["body"] == "cancel"
    assert shortcut["last_mm"] < 3 < shortcut["peak_mm"]
    reverse = subprocess.run(
        [cli, "compare", runs / "candidate", runs / "baseline", "--json"],
        cwd=work,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    fixed = json.loads(reverse.stdout)
    assert fixed["verdict"] == "PASS" and fixed["counts"]["improved"] == 1
    print("Verified Gymnasium early endings, the step 3 violation and the reverse comparison.")


def check_rules(work: Path, cli: Path, env: dict[str, str]) -> None:
    """Check both documented custom-rule gates using the installed Gymnasium extra."""
    subprocess.run(
        [cli, "init", "--example", "rules"],
        cwd=work,
        env=env,
        check=True,
    )
    subprocess.run(
        [cli.with_name("python"), "-I", "custom_rules.py", "runs/rules"],
        cwd=work,
        env=env,
        check=True,
    )
    rules = work / "runs/rules"
    assert (rules / "index.html").is_file()
    for policy in ("baseline", "shortcut", "adjusted"):
        manifest = json.loads((rules / policy / "manifest.json").read_text())
        assert manifest["schema"] == "faultline.trace/5"
    for before, after, expected in (
        ("baseline", "shortcut", 1),
        ("shortcut", "adjusted", 0),
    ):
        gate = subprocess.run(
            [cli, "compare", rules / before, rules / after, "--json"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
        )
        assert gate.returncode == expected, gate
        result = json.loads(gate.stdout)
        assert result["verdict"] == ("FAIL" if expected else "PASS")
        changes = result["cases"][0]["constraint_changes"]
        assert {check["name"] for check in changes} == {"Button interlock", "Confirm speed"}
    print("Verified v5 custom checks, a blocked shortcut and a passing correction.")


def check_quickstart(wheel: Path) -> None:
    """Resolve the exact install by name against this wheel, even before publication."""
    demo, route, drawer, gymnasium = quickstart_commands()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        wheels = folder / "wheels"
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("VIRTUAL_ENV", None)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--only-binary=:all:",
                "--dest",
                str(wheels),
                f"{wheel}[sim,gymnasium]",
            ],
            check=True,
            cwd=folder,
            env=env,
        )
        assert (wheels / wheel.name).read_bytes() == wheel.read_bytes()
        # The install below must never resolve another Faultline build from an index.
        env.update(PIP_NO_INDEX="1", PIP_FIND_LINKS=wheels.as_uri(), PIP_NO_CACHE_DIR="1")
        work = folder / "empty"
        work.mkdir()
        subprocess.run(
            ["bash", "-euc", demo],
            cwd=work,
            env=env,
            check=True,
        )
        activate = "source .venv/bin/activate"
        # Exercise the gymnasium extra before the sim extra can supply MuJoCo.
        buttons = subprocess.run(
            ["bash", "-euc", f"{activate}\n{gymnasium}"], cwd=work, env=env
        )
        assert buttons.returncode == 1, buttons
        check_gymnasium(work, work / ".venv/bin" / DIST, env)
        check_rules(work, work / ".venv/bin" / DIST, env)
        subprocess.run(
            ["bash", "-euc", f"{activate}\n{route}\n{drawer}\npython -m pip check"],
            cwd=work,
            env=env,
            check=True,
        )
        assert (work / "mujoco_pair.py").read_bytes() == (
            ROOT / "src" / PACKAGE / "mujoco_pair.py"
        ).read_bytes()
        for path, step, samples in (("faultline-demo", 42, 101), ("runs/route", 301, 1001)):
            report = work / path / "report"
            result = json.loads((report / "comparison.json").read_text())
            assert result["verdict"] == "PASS" and result["counts"]["improved"] == 1
            case = result["cases"][0]
            assert case["baseline"]["completion"] == case["candidate"]["completion"] == "PASS"
            assert case["baseline"]["constraint"] == "FAIL"
            assert case["candidate"]["constraint"] == "PASS"
            assert case["baseline"]["first_observed"]["step"] == step
            assert case["baseline"]["samples"] == case["candidate"]["samples"] == samples
            assert case["candidate"]["first_observed"] is None
            assert "faultline.comparison/1" in (report / "index.html").read_text(
                encoding="utf-8"
            )
            blocked = work / path / "regression/comparison.json"
            regression = json.loads(blocked.read_text())
            assert regression["verdict"] == "FAIL" and regression["counts"]["regressed"] == 1
            assert regression["cases"][0]["candidate"]["first_observed"]["step"] == step
        check_comparisons(work, work / ".venv/bin" / DIST, env)
        follow = subprocess.run(
            [
                "bash",
                "-euc",
                f"{activate}\n{DIST} init --example follow-up\n"
                "python mujoco_follow_up.py runs/follow-up",
            ],
            cwd=work,
            env=env,
        )
        assert follow.returncode == 1
        checked = json.loads((work / "runs/follow-up/report/comparison.json").read_text())
        assert checked["verdict"] == "FAIL"
        assert checked["transitions"]["completion"]["both_passed"] == 1
        assert checked["transitions"]["follow_up"]["lost"] == 1
        assert checked["cases"][0]["candidate"]["follow_up"]["first_loss_step"] == 175
        page = (work / "faultline-drawer/index.html").read_text(encoding="utf-8")
        assert "connect-src 'none'" in page
        demo_data = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
        assert demo_data["report"]["verdict"] == "FAIL"
        assert demo_data["example"]["alternative"]["verdict"] == "PASS"
        assert (
            demo_data["report"]["gate"] == demo_data["example"]["alternative"]["gate"] == "all"
        )
        for folder, verdict in [("regression", "FAIL"), ("report", "PASS")]:
            path = work / "faultline-drawer" / folder
            report = json.loads((path / "comparison.json").read_text())
            assert report["verdict"] == verdict
            assert (path / "index.html").is_file()
            if folder == "regression":
                changes = report["cases"][0]["motion_changes"]
                assert {(item["body"], item["change"]) for item in changes} == {
                    ("glass", "regressed"),
                    ("milk", "improved"),
                }
        print("Verified the README and PyPI quickstart, including the editable MuJoCo scene.")


def main() -> None:
    if not __debug__:
        raise SystemExit("Run distribution checks with Python assertions enabled")
    dist = ROOT / "dist"
    wheel = dist / f"{PACKAGE}-{VERSION}-py3-none-any.whl"
    source = dist / f"{PACKAGE}-{VERSION}.tar.gz"
    assert set(dist.iterdir()) == {wheel, source}, "Expected one wheel and one source archive"
    check_archives(wheel, source)
    for artifact in (wheel, source):
        check_install(artifact)
    check_quickstart(wheel)


if __name__ == "__main__":
    main()
