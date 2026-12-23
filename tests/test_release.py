"""Exercise both release workflows offline. No real GitHub CLI or credentials."""

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = "harshahemanth/faultline-robotics"
COMMIT = "a" * 40
OBJECT = "b" * 40
TAG = "v0.1.0a2"


def workflow(name):
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / f"{name}.yml"
    # The base loader keeps the YAML key 'on' as a string.
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_only_new_upstream_version_tags_dispatch_main_without_checkout():
    trigger = workflow("release-tag")
    assert trigger["on"] == {"push": {"tags": ["v[0-9]*.[0-9]*.[0-9]*"]}}
    assert trigger["permissions"] == {}
    job = trigger["jobs"]["request"]
    assert job["permissions"] == {"actions": "write"}
    assert REPO in job["if"] and "github.ref_type == 'tag'" in job["if"]
    for condition in ["github.event.created", "!github.event.deleted", "!github.event.forced"]:
        assert condition in job["if"]
    assert len(job["steps"]) == 1 and "uses" not in job["steps"][0]


def test_publisher_is_main_only_and_blank_dispatch_cannot_upload():
    workflow_data = workflow("publish")
    assert set(workflow_data["on"]) == {"workflow_dispatch"}
    inputs = workflow_data["on"]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"approved_commit", "release_tag"}
    assert all(field["default"] == "" for field in inputs.values())
    assert workflow_data["permissions"] == {}
    jobs = workflow_data["jobs"]
    build, publish, release = (jobs[k] for k in ("build", "publish", "github-release"))
    assert build["permissions"] == {"contents": "read", "actions": "read"}
    assert REPO in build["if"] and "refs/heads/main" in build["if"]
    check = next(s for s in build["steps"] if s.get("id") == "check")
    assert check["if"] == "inputs.approved_commit != '' || inputs.release_tag != ''"
    assert check["run"] == "python scripts/check_release.py"
    artifact = build["steps"][-1]
    assert "steps.check.outputs.tag_object != ''" in artifact["if"]
    assert publish["needs"] == "build"
    assert "inputs.approved_commit == github.sha" in publish["if"]
    assert "needs.build.outputs.tag_object != ''" in publish["if"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {
        "id-token": "write",
        "contents": "read",
        "actions": "read",
    }
    download, guard, upload = publish["steps"]
    assert "run" in guard
    assert download["with"]["name"] == artifact["with"]["name"]
    assert download["uses"].startswith("actions/download-artifact@")
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish@")
    assert "password" not in upload.get("with", {})
    assert release["needs"] == ["build", "publish"]
    assert release["if"] == "needs.publish.result == 'success'"
    assert release["permissions"] == {"contents": "write"}
    for name, job in jobs.items():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"(actions|pypa)/[\w-]+@[a-f0-9]{40}", step["uses"])
                assert name == "build" or "checkout" not in step["uses"]


@pytest.fixture
def validator(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_release as guard

    monkeypatch.setattr(guard, "ROOT", tmp_path)
    output = tmp_path / "outputs"
    for key, val in {
        "GITHUB_SHA": COMMIT,
        "APPROVED_COMMIT": COMMIT,
        "RELEASE_TAG": TAG,
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_OUTPUT": str(output),
    }.items():
        monkeypatch.setenv(key, val)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="faultline-robotics"\nversion="0.1.0a2"\n'
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## 0.1.0a2 · Tasks\n- New checks\n\n## 0.1.0a1\n- Old checks"
    )
    state = SimpleNamespace(
        main=COMMIT,
        tag=COMMIT,
        annotated=False,
        output=output,
        elapsed=0,
        runs=[
            {
                "headSha": COMMIT,
                "headBranch": "main",
                "event": "push",
                "status": "completed",
                "conclusion": "success",
            }
        ],
    )

    def read(*args):
        base = f"repos/{REPO}/git"
        if args == ("api", f"{base}/ref/heads/main"):
            return {"object": {"type": "commit", "sha": state.main}}
        if args == ("api", f"{base}/ref/tags/{TAG}") and state.annotated:
            return {"object": {"type": "tag", "sha": OBJECT}}
        if args == (
            "api",
            f"{base}/tags/{OBJECT}" if state.annotated else f"{base}/ref/tags/{TAG}",
        ):
            return {"object": {"type": "commit", "sha": state.tag}}
        assert args[:2] == ("run", "list")
        for option, value in [
            ("--commit", COMMIT),
            ("--event", "push"),
            ("--branch", "main"),
            ("--workflow", "ci.yml"),
        ]:
            assert args[args.index(option) + 1] == value
        if not state.runs:
            return []
        return [state.runs.pop(0)]

    def advance(seconds):
        state.elapsed += seconds

    monkeypatch.setattr(guard, "gh", read)
    monkeypatch.setattr(
        guard, "time", SimpleNamespace(sleep=advance, monotonic=lambda: state.elapsed)
    )
    return guard, state


@pytest.mark.parametrize("annotated", [True, False])
def test_release_waits_for_ci_and_pins_the_original_tag_object(validator, annotated):
    guard, state = validator
    state.annotated = annotated
    state.runs.insert(0, dict(state.runs[0], status="queued", conclusion=None))
    guard.main()
    out = dict(line.split("=", 1) for line in state.output.read_text().splitlines())
    assert state.elapsed > 0 and out["tag_object"] == (OBJECT if annotated else COMMIT)
    assert out["prerelease"] == "true"
    notes = json.loads(out["notes"])
    assert "New checks" in notes and "Old checks" not in notes
    assert "faultline-robotics==0.1.0a2" in notes


@pytest.mark.parametrize(
    "name,value",
    [
        ("APPROVED_COMMIT", ""),
        ("APPROVED_COMMIT", OBJECT),
        ("APPROVED_COMMIT", COMMIT[:-1]),
        ("RELEASE_TAG", ""),
        ("RELEASE_TAG", "v0.1.0a1"),
        ("RELEASE_TAG", "v0.1.0a2.dev0"),
        ("RELEASE_TAG", "v0.1.0a2\nextra"),
        ("RELEASE_TAG", "v00.1.0a2"),
        ("GITHUB_REF", "refs/heads/other"),
        ("GITHUB_REPOSITORY", "fork/faultline-robotics"),
    ],
)
def test_block_wrong_or_partial_inputs(validator, monkeypatch, name, value):
    guard, state = validator
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        guard.main()
    assert not state.output.exists()


@pytest.mark.parametrize(
    "change", ["main", "tag", "annotated", "failed", "missing", "pr", "stale"]
)
def test_block_stale_refs_or_missing_green_ci(validator, change):
    guard, state = validator
    if change == "main":
        state.main = "d" * 40
    elif change in ("tag", "annotated"):
        state.annotated = change == "annotated"
        state.tag = "d" * 40
    elif change == "failed":
        state.runs[0]["conclusion"] = "failure"
    elif change == "missing":
        state.runs = []
    elif change == "pr":
        state.runs[0]["event"] = "pull_request"
    else:
        state.runs[0]["headSha"] = OBJECT
    with pytest.raises(ValueError):
        guard.main()
    assert not state.output.exists()


def shell(tmp_path, job, **overrides):
    """Run the actual shell from YAML. Only our fake gh and Bash builtins are available."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Requires Bash")
    name = "release-tag" if job == "request" else "publish"
    steps = workflow(name)["jobs"][job]["steps"]
    (command,) = (step["run"] for step in steps if "run" in step)
    fixture = """
    gh() {
      case "$1 $2" in
        "api repos/$GITHUB_REPOSITORY/git/ref/heads/main") echo "$MAIN" ;;
        "api repos/$GITHUB_REPOSITORY/git/ref/tags/$RELEASE_TAG") echo "$REMOTE_TAG" ;;
        "run list") echo "$CI_RESULT" ;;
        "release create"|"workflow run") printf '%s\\0' "$@" > args ;;
        *) exit 99 ;;
      esac
    }
    """
    env = {
        "PATH": "/nonexistent",
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_SHA": COMMIT,
        "GITHUB_REF_NAME": TAG,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_STEP_SUMMARY": "summary",
        "MAIN": COMMIT,
        "REMOTE_TAG": OBJECT,
        "TAG_OBJECT": OBJECT,
        "RELEASE_TAG": TAG,
        "CI_RESULT": "success",
        "PRERELEASE": "true",
        "NOTES": "Checks\n$(exit 42)\n`demo`",
        **overrides,
    }
    result = subprocess.run(
        [bash, "-c", fixture + command], env=env, cwd=tmp_path, text=True, capture_output=True
    )
    path = tmp_path / "args"
    args = path.read_text().split("\0")[:-1] if path.exists() else []
    return result, args


@pytest.mark.parametrize("tag", ["v0.1.0a2", "v1.2.3b4", "v1.0.0rc1", "v1.2.3"])
def test_tag_dispatch_pins_workflow_branch_tag_and_sha(tmp_path, tag):
    result, args = shell(tmp_path, "request", GITHUB_REF_NAME=tag)
    assert result.returncode == 0, result.stderr
    assert args == [
        "workflow",
        "run",
        "publish.yml",
        "--repo",
        REPO,
        "--ref",
        "main",
        "-f",
        f"approved_commit={COMMIT}",
        "-f",
        f"release_tag={tag}",
    ]


@pytest.mark.parametrize(
    "tag", ["v0.1.0a2.dev0", "v1.0.0-alpha", "v1.0.0;exit", "v1.2.3+local"]
)
def test_ignore_non_release_tags(tmp_path, tag):
    result, args = shell(tmp_path, "request", GITHUB_REF_NAME=tag)
    assert result.returncode == 0 and not args


@pytest.mark.parametrize(
    "changes,allowed",
    [
        ({}, True),
        ({"MAIN": OBJECT}, False),
        ({"REMOTE_TAG": COMMIT}, False),
        ({"CI_RESULT": "failure"}, False),
        ({"CI_RESULT": ""}, False),
    ],
)
def test_pypi_rechecks_refs_and_ci_after_build(tmp_path, changes, allowed):
    result, args = shell(tmp_path, "publish", **changes)
    assert (result.returncode == 0) is allowed, result.stderr
    assert not args


@pytest.mark.parametrize("tag,prerelease", [(TAG, True), ("v1.0.0", False)])
def test_github_release_uses_existing_tag_and_treats_notes_as_data(tmp_path, tag, prerelease):
    result, args = shell(
        tmp_path, "github-release", RELEASE_TAG=tag, PRERELEASE=json.dumps(prerelease)
    )
    assert result.returncode == 0, result.stderr
    assert args[:3] == ["release", "create", tag]
    assert "--verify-tag" in args and args[args.index("--target") + 1] == COMMIT
    assert ("--prerelease" in args) is prerelease
    assert ("--latest=false" in args) is prerelease
    assert args[args.index("--notes") + 1] == "Checks\n$(exit 42)\n`demo`"


def test_github_release_stops_if_the_tag_moved(tmp_path):
    result, args = shell(tmp_path, "github-release", REMOTE_TAG=COMMIT)
    assert result.returncode != 0 and not args
