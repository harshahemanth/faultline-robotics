"""Validate a tag on main before building distributions. This script only reads GitHub."""

import json
import os
import re
import subprocess
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "harshahemanth/faultline-robotics"
NUMBER = r"(?:0|[1-9][0-9]*)"
TAG = re.compile(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}(?P<pre>(?:a|b|rc){NUMBER})?")
SHA = re.compile(r"[0-9a-f]{40}")


def gh(*args: str):
    return json.loads(subprocess.check_output(["gh", *args], text=True))


def check_refs(tag: str, commit: str) -> str:
    """Resolve a lightweight or annotated tag. Pin the original object for later checks."""
    base = f"repos/{REPO}/git"
    main = gh("api", f"{base}/ref/heads/main")["object"]
    if main["type"] != "commit" or main["sha"] != commit:
        raise ValueError("The approved commit is no longer the tip of main")
    ref = gh("api", f"{base}/ref/tags/{tag}")["object"]
    original = ref["sha"]
    if not SHA.fullmatch(original):
        raise ValueError("Invalid release tag object")
    if ref["type"] == "tag":
        ref = gh("api", f"{base}/tags/{original}")["object"]
    if ref["type"] != "commit" or ref["sha"] != commit:
        raise ValueError("The release tag must point directly to the approved main commit")
    return original


def wait_for_ci(commit: str) -> None:
    """A tag can arrive while the matching push workflow is still starting."""
    deadline = time.monotonic() + 25 * 60
    while True:
        runs = gh(
            "run",
            "list",
            "--repo",
            REPO,
            "--workflow",
            "ci.yml",
            "--branch",
            "main",
            "--event",
            "push",
            "--commit",
            commit,
            "--limit",
            "1",
            "--json",
            "headSha,headBranch,event,status,conclusion",
        )
        if runs:
            run = runs[0]
            if (run["headSha"], run["headBranch"], run["event"]) != (commit, "main", "push"):
                raise ValueError("Unexpected CI run for release commit")
            if run["status"] == "completed":
                if run["conclusion"] != "success":
                    raise ValueError("The main push CI run did not pass")
                return
        if time.monotonic() >= deadline:
            raise ValueError("Timed out waiting for main push CI")
        print("Waiting for the matching main push CI run...", flush=True)
        time.sleep(20)


def release_notes(tag: str, changelog: str) -> str:
    version = tag[1:]
    sections = re.split(r"^## ", changelog, flags=re.MULTILINE)[1:]
    changes = next(
        (
            section.partition("\n")[2].strip()
            for section in sections
            if section.split(maxsplit=1)[:1] == [version]
        ),
        "",
    )
    link = f"https://pypi.org/project/faultline-robotics/{version}/"
    install = f"python -m pip install faultline-robotics=={version}"
    return f"{changes}\n\n[PyPI package]({link})\n\n```sh\n{install}\n```".lstrip()


def main() -> None:
    tag = os.environ["RELEASE_TAG"]
    commit = os.environ["APPROVED_COMMIT"]
    if os.environ["GITHUB_REPOSITORY"] != REPO or os.environ["GITHUB_REF"] != "refs/heads/main":
        raise ValueError("Releases run only from the upstream main branch")
    if not SHA.fullmatch(commit) or commit != os.environ["GITHUB_SHA"]:
        raise ValueError("Use the full SHA of the main commit selected for this run")
    matched = TAG.fullmatch(tag)
    if not matched:
        raise ValueError("Use a tag like v0.1.0a2, v0.1.0b1, v0.1.0rc1 or v0.1.0")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if project["name"] != "faultline-robotics" or tag != f"v{project['version']}":
        raise ValueError("The tag must match the faultline-robotics version in pyproject.toml")
    tag_object = check_refs(tag, commit)
    wait_for_ci(commit)
    notes = release_notes(tag, (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"tag_object={tag_object}", file=output)
        print(f"prerelease={json.dumps(bool(matched['pre']))}", file=output)
        print(f"notes={json.dumps(notes)}", file=output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
