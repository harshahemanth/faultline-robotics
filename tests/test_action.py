"""Run the action's real shell step and exercise PR comments without a GitHub token."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def publish_workflow():
    yaml = pytest.importorskip("yaml")
    # Preserve 'on' as a key instead of converting it to a YAML 1.1 boolean.
    path = ROOT / ".github" / "workflows" / "publish.yml"
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_publishing_is_manual_and_only_the_upload_job_can_request_a_token():
    release = publish_workflow()
    assert set(release["on"]) == {"workflow_dispatch"}
    inputs = release["on"]["workflow_dispatch"]["inputs"]
    assert inputs["approved_commit"]["default"] == ""
    assert release["permissions"] == {}
    build, publish = release["jobs"]["build"], release["jobs"]["publish"]
    assert build["permissions"] == {"contents": "read", "actions": "read"}
    assert "refs/heads/main" in build["if"]
    assert publish["needs"] == "build"
    assert "inputs.approved_commit == github.sha" in publish["if"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    download, upload = publish["steps"]
    assert download["with"]["name"] == build["steps"][-1]["with"]["name"]
    assert re.fullmatch(r"actions/download-artifact@[a-f0-9]{40}", download["uses"])
    assert re.fullmatch(r"pypa/gh-action-pypi-publish@[a-f0-9]{40}", upload["uses"])
    assert "password" not in upload.get("with", {})
    for step in build["steps"]:
        if "uses" in step:
            assert re.fullmatch(r"actions/[\w-]+@[a-f0-9]{40}", step["uses"])


@pytest.mark.parametrize(
    "approved,conclusion,allowed",
    [
        ("b" * 40, "success", False),
        ("a" * 40, "failure", False),
        ("a" * 40, "", False),
        ("a" * 40, "success", True),
    ],
)
def test_publish_guard_requires_the_approved_green_commit(approved, conclusion, allowed):
    if not shutil.which("bash"):
        pytest.skip("Bash runner required")
    guard = publish_workflow()["jobs"]["build"]["steps"][0]["run"]
    # Run the workflow's shell with a fake read-only GitHub CLI and no credentials.
    script = 'gh() { printf "%s" "$CHECK_RESULT"; }\n' + guard
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            "APPROVED_COMMIT": approved,
            "GITHUB_SHA": "a" * 40,
            "GITHUB_REPOSITORY": "example/repo",
            "CHECK_RESULT": conclusion,
        },
        capture_output=True,
    )
    assert (result.returncode == 0) is allowed


def test_pinned_actions_and_permissions():
    yaml = pytest.importorskip("yaml")
    ci = workflow()
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    steps = action["runs"]["steps"] + [s for j in ci["jobs"].values() for s in j["steps"]]
    for step in steps:
        if "uses" in step and step["uses"] != "./":
            assert re.fullmatch(r"actions/[\w-]+@[a-f0-9]{40}", step["uses"])
    assert ci["permissions"] == {"contents": "read"}
    comment = ci["jobs"]["comment"]
    assert "FAULTLINE_PR_COMMENTS" in comment["if"]
    assert "head.repo.full_name == github.repository" in comment["if"]
    assert comment["permissions"] == {"pull-requests": "write"}
    assert len(comment["steps"]) == 1
    assert "checkout" not in comment["steps"][0]["uses"]


@pytest.mark.parametrize(
    ("before", "after", "minimum", "expected", "code"),
    [
        ("A", "B", 2, "PASS", "0"),
        ("B", "A", 2, "FAIL", "1"),
        ("A", "B", 3, "INSUFFICIENT_DATA", "2"),
    ],
)
def test_bash_score_step(tmp_path, before, after, minimum, expected, code):
    if not shutil.which("bash"):
        pytest.skip("Bash runner required")
    # The composite action invokes an isolated, installed package.
    check = subprocess.run(
        [sys.executable, "-I", "-c", "from faultline_robotics import compare"],
        capture_output=True,
    )
    if check.returncode:
        pytest.skip("Run in an installed environment to exercise the composite action")
    out = tmp_path / "outputs"
    summary = tmp_path / "summary"
    env = dict(
        os.environ,
        INSTALL="false",
        RUNNER_TEMP=str(tmp_path),
        GITHUB_STEP_SUMMARY=str(summary),
        GITHUB_OUTPUT=str(out),
        GITHUB_ACTION_PATH=str(ROOT),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        BASELINE="examples/libero/3.3.7/" + before,
        CANDIDATE="examples/libero/3.3.7/" + after,
        MINIMUM=str(minimum),
        RULE="all",
        CLIP="docs/measurements/libero-reset-03-337.mp4",
    )
    subprocess.run(["bash", "scripts/action.sh"], cwd=ROOT, check=True, env=env)
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs["verdict"] == expected
    assert outputs["status"] == code
    assert json.loads(outputs["counts"])["step"] == 3132
    assert expected in summary.read_text()
    assert (Path(outputs["report"]) / "index.html").stat().st_size > 600000


@pytest.mark.parametrize("exists", [False, True])
def test_mocked_bot_comment(exists):
    if not shutil.which("node"):
        pytest.skip("Optional Node runtime required for GitHub script")
    script = workflow()["jobs"]["comment"]["steps"][0]["with"]["script"]
    # Provide just the API calls the workflow may use. No network or repository token.
    program = (
        """
    const context = {repo:{owner:"owner",repo:"repo"},issue:{number:123}}
    const old = {id:5, user:{login:'github-actions[bot]'},body:'<!-- faultline:comparison -->'}
    const impostor = {...old, id:10, user:{login:'other-user'}}
    const github = {
      paginate: async () => process.env.EXISTS === 'yes' ? [impostor,old] : [impostor],
      rest:{issues:{
        updateComment: async params => console.log(JSON.stringify(params)),
        createComment: async params => console.log(JSON.stringify(params))
      }}
    }
    ;(async () => {
    """
        + script
        + "\n})().catch(e=>{console.error(e);process.exit(1)})"
    )
    url = "https://github.com/owner/repo/actions/runs/123/artifacts/456"
    counts = {
        "regressed": 1,
        "improved": 0,
        "still_failing": 0,
        "candidate_failed": 1,
        "total": 2,
        "paired": 2,
        "inconclusive": 0,
        "side": "candidate",
        "seconds": 6.264,
        "step": 3132,
    }
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_SERVER_URL": "https://github.com",
        "VERDICT": "FAIL",
        "EXISTS": "yes" if exists else "no",
        "COUNTS": json.dumps(counts),
        "ARTIFACT": url if exists else "https://invalid.example/attacker",
    }
    result = subprocess.run(
        ["node", "-e", program], env=env, text=True, capture_output=True, check=True
    )
    params = json.loads(result.stdout)
    assert ("comment_id" in params) == exists
    assert params.get("comment_id", 5) == 5
    assert "step 3132" in params["body"]
    assert (url in params["body"]) == exists
    assert "invalid.example" not in params["body"]
