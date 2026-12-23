"""Run the action's real shell step and exercise PR comments without a GitHub token."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from faultline_robotics import compare
from faultline_robotics.reporting import markdown

ROOT = Path(__file__).resolve().parents[1]


def workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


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
    counts = json.loads(outputs["counts"])
    assert counts["step"] == 3132 and counts["rule"] == "displacement_m"
    assert counts["value"] == pytest.approx(0.01012954571)
    assert counts["limit"] == 0.01
    if expected == "FAIL" and shutil.which("node"):
        assert_preview(counts)
    assert expected in summary.read_text()
    assert (Path(outputs["report"]) / "index.html").stat().st_size > 600000


def mock_comment(counts, *, exists):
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
    assert (url in params["body"]) == exists
    assert "invalid.example" not in params["body"]
    return params["body"]


def assert_preview(counts):
    comment = mock_comment(counts, exists=True)
    preview = (ROOT / "README.md").read_text().split("### Pull request preview", 1)[1]
    preview = preview.split("## Guides", 1)[0]
    quoted = [s.removeprefix("> ") for s in preview.splitlines() if s.startswith("> ")]
    # The public example links to permanent evidence instead of a temporary artifact.
    assert comment.split("\n\n")[1:-1] == quoted[:-1]
    assert quoted[-1].endswith("(docs/ci.md#sample-report)")


def test_documented_regression_uses_the_recorded_evidence():
    data = ROOT / "examples/libero/3.3.7"
    report = compare(data / "B", data / "A", min_pairs=2)
    event = report["cases"][0]["first_new_motion"]
    counts = dict(report["counts"], paired=report["paired"], total=report["total"])
    assert_preview(dict(counts, side="candidate", **event))
    expected = markdown(report).splitlines()
    documented = (ROOT / "docs/ci.md").read_text().split("#### Faultline · FAIL", 1)[1]
    assert [line for line in documented.splitlines() if line] == [s for s in expected[1:] if s]


@pytest.mark.parametrize(
    ("rule", "value", "expected"),
    [
        ("rotation_rad", 0.25, "Rotation 0.2500 rad (limit 0.2000 rad)"),
        ("@untrusted", 1.0, None),
        ("displacement_m", "@untrusted", None),
    ],
)
def test_mocked_bot_comment(rule, value, expected):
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
        "rule": rule,
        "value": value,
        "limit": 0.2,
    }
    body = mock_comment(counts, exists=False)
    assert "step 3132" in body
    assert "1 candidate failure in" in body
    assert "@untrusted" not in body
    if expected:
        assert expected in body
    else:
        assert "limit" not in body
