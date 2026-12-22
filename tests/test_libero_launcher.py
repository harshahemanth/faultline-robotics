"""Test shell routing with a stand-in executable. No Docker socket or network."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="Bash launcher")


def launch(tmp_path, *args, failure=""):
    experiment = tmp_path / "experiments" / "libero"
    experiment.mkdir(parents=True)
    script = experiment / "run.sh"
    shutil.copyfile(ROOT / "experiments/libero/run.sh", script)
    (experiment / "Dockerfile").write_text("FROM scratch\n")
    stand_in = tmp_path / "docker"
    stand_in.write_text("""#!/usr/bin/env bash
echo "$*" >> "$CALLS"
if [[ "$1" == build ]]; then cat > "$CALLS.input"; fi
if [[ -n "$FAIL" && "$*" == *"$FAIL"* ]]; then
    echo 'test error' >&2
    exit 7
fi
""")
    stand_in.chmod(0o700)
    calls = tmp_path / "calls"
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "CALLS": str(calls),
        "FAIL": failure,
    }
    if args == ("--verify-inputs", "capture with space"):
        capture = tmp_path / args[1]
        capture.mkdir()
        (capture / "camera-pair.json").write_text("{}")
        for condition in ("canonical", "extra_180"):
            case = capture / condition / "reset-00"
            case.mkdir(parents=True)
            (case / "decisions.parquet").write_bytes(b"fixture")
    result = subprocess.run(
        ["bash", str(script), *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    log = next((tmp_path / "runs/libero").glob("run-*/run.log"), None)
    return (
        result,
        calls.read_text().splitlines() if calls.exists() else [],
        log.read_text() if log else "",
    )


@pytest.mark.parametrize(
    ("args", "entry"),
    [
        (("--act", "--index", "3"), "/experiment/pair.py /output --index 3"),
        (("--diagnose",), "/experiment/diagnose.py /examples /output/diagnostics.json"),
        (("--controls", "2"), "/experiment/run.py --controls 2"),
        (("--camera-pair",), "/experiment/run.py --camera-pair"),
        (
            ("--verify-inputs", "capture with space"),
            "/experiment/verify_inputs.py /recorded --output /output/predictions.json",
        ),
    ],
)
def test_uses_only_dockerfile_for_build_and_isolates_inference(tmp_path, args, entry):
    result, calls, _ = launch(tmp_path, *args)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 4
    assert calls[1].endswith(" -")
    assert (tmp_path / "calls.input").read_text() == "FROM scratch\n"
    assert "/experiment/artifacts.py" in calls[2]
    assert ("--assets-only" in calls[2]) == (args[0] in ("--act", "--diagnose"))
    assert "dst=/output" not in calls[2]
    assert calls[3].endswith(entry)
    assert "/recorded" not in calls[2]
    if args[0] == "--verify-inputs":
        assert f"src={tmp_path / args[1]},dst=/recorded,readonly" in calls[3]
    else:
        assert "dst=/recorded" not in calls[3]
    for command in calls[2:]:
        assert f"--user {os.getuid()}:{os.getgid()}" in command
        assert "-e USER=faultline" in command
        assert "-e LOGNAME=faultline" in command
        assert "-e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor" in command
    for option in (
        "--network none",
        "HF_HUB_OFFLINE=1",
        "--cap-drop ALL",
        "dst=/src,readonly",
        "dst=/experiment,readonly",
        "dst=/examples,readonly",
    ):
        assert option in calls[3]


@pytest.mark.parametrize(
    ("fail", "count", "code"),
    [("version", 1, 1), ("build", 2, 1), ("artifacts.py", 3, 1), ("pair.py", 4, 7)],
)
def test_failure_is_logged_and_stops_later_commands(tmp_path, fail, count, code):
    result, calls, log = launch(tmp_path, "--act", failure=fail)
    assert len(calls) == count
    assert result.returncode == code and "test error" in log


@pytest.mark.parametrize("args", [(), ("missing",), ("empty",), ("partial",), ("a", "b")])
def test_verify_requires_captured_inputs_before_docker(tmp_path, args):
    (tmp_path / "empty").mkdir()
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "camera-pair.json").write_text("{}")
    result, calls, log = launch(tmp_path, "--verify-inputs", *args)
    assert result.returncode == 2 and result.stderr
    assert calls == [] and log == ""
