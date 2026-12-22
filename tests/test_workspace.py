"""Workspace discovery and selection shared by the dashboard and MCP."""

import pytest

from faultline_robotics import save
from faultline_robotics.demo import example
from faultline_robotics.workspace import Workspace


@pytest.mark.parametrize(
    "bad",
    ["..", "../escape", "/absolute", "", "a//b", "./dir", "~", "a/..", "a\\b", "file:abc"],
)
def test_workspace_scope(tmp_path, bad):
    with pytest.raises(ValueError):
        Workspace(tmp_path).resolve(bad)


def test_workspace_rejects_links(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "outside").symlink_to(tmp_path)
    (root / "inside").mkdir()
    (root / "inside" / "states.parquet").symlink_to(tmp_path / "other")
    w = Workspace(root)
    for name in ("outside", "inside"):
        with pytest.raises(ValueError):
            w.resolve(name)
    assert w.inventory()["total"] == 0


def test_inventory_paginates_suites_recordings_and_tests(tmp_path):
    save(example("transient"), tmp_path / "rollouts" / "beta")
    save(example("clean"), tmp_path / "rollouts" / "alpha")
    save(example("clean"), tmp_path / ".hidden")
    (tmp_path / "saved").mkdir()
    (tmp_path / "saved" / "start.json").write_text("{}")
    workspace = Workspace(tmp_path)
    assert workspace.inventory(limit=2) == {
        "items": [
            {"kind": "suite", "id": "rollouts", "cases": 2},
            {"kind": "recording", "id": "rollouts/alpha"},
        ],
        "total": 4,
        "offset": 0,
    }
    assert workspace.inventory(offset=2, limit=2) == {
        "items": [
            {"kind": "recording", "id": "rollouts/beta"},
            {"kind": "test", "id": "saved"},
        ],
        "total": 4,
        "offset": 2,
    }
    assert workspace.inventory(offset=4)["items"] == []


@pytest.mark.parametrize("offset,limit", [(-1, 5), (True, 1), (0, 0), (0, 501), (0, 1.5)])
def test_inventory_rejects_invalid_pagination(tmp_path, offset, limit):
    with pytest.raises(ValueError, match="Invalid pagination"):
        Workspace(tmp_path).inventory(offset=offset, limit=limit)


def test_recording_selection_rejects_a_suite(tmp_path):
    save(example("clean"), tmp_path / "suite" / "one")
    workspace = Workspace(tmp_path)
    assert workspace.resolve("suite/one", recording=True) == workspace.root / "suite" / "one"
    with pytest.raises(ValueError, match="Select a recording"):
        workspace.resolve("suite", recording=True)


def test_ambiguous_recordings_are_excluded_from_inventory(tmp_path):
    save(example("clean"), tmp_path / "ambiguous")
    (tmp_path / "ambiguous" / "libero.json").write_text("{}")
    workspace = Workspace(tmp_path)
    with pytest.raises(ValueError, match="Cannot mix"):
        workspace.resolve("ambiguous")
    assert workspace.inventory()["items"] == []


def test_workspace_root_must_be_a_directory(tmp_path):
    path = tmp_path / "file"
    path.touch()
    with pytest.raises(ValueError, match="directory"):
        Workspace(path)
