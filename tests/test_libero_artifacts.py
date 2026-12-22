"""Exercise the public snapshot cache without fetching a model or importing Torch."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/libero"


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    import artifacts

    for key in ("ASSET_DIR", "POLICY_DIR", "BACKBONE_DIR"):
        monkeypatch.setattr(artifacts, key, tmp_path / key)
    for rev in (artifacts.POLICY_REV, artifacts.BACKBONE_REV, artifacts.ASSETS_REV):
        content = hashlib.sha256(rev.encode()).hexdigest()
        tree = hashlib.sha256(f"{content}  nested/example.txt\n".encode()).hexdigest()
        monkeypatch.setitem(artifacts.SNAPSHOTS, rev, tree)
    return artifacts


def fill(directory, rev):
    (directory / "nested").mkdir(parents=True, exist_ok=True)
    (directory / "nested/example.txt").write_text(rev)


def test_complete_public_cache_works_offline(cache, monkeypatch):
    fill(cache.POLICY_DIR, cache.POLICY_REV)
    fill(cache.BACKBONE_DIR, cache.BACKBONE_REV)
    fill(cache.ASSET_DIR, cache.ASSETS_REV)
    (cache.ASSET_DIR / ".cache").mkdir()
    (cache.ASSET_DIR / ".cache/metadata").write_text("local only")
    (cache.ASSET_DIR / ".gitattributes").write_text("attributes")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    cache.fetch()
    cache.verify_weights()


def test_only_missing_public_snapshot_is_fetched(cache, monkeypatch):
    fill(cache.ASSET_DIR, cache.ASSETS_REV)
    fill(cache.BACKBONE_DIR, cache.BACKBONE_REV)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        fill(kwargs["local_dir"], kwargs["revision"])

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download)
    )
    cache.fetch()
    cache.fetch()
    assert [c["repo_id"] for c in calls] == [cache.POLICY]
    assert calls[0]["revision"] == cache.POLICY_REV
    assert calls[0]["token"] is False


@pytest.mark.parametrize(
    "fault", ["missing", "changed", "renamed", "extra", "pointer", "symlink"]
)
def test_snapshot_cannot_pass_with_incomplete_or_wrong_content(cache, fault):
    path = cache.POLICY_DIR
    fill(path, cache.POLICY_REV)
    file = path / "nested/example.txt"
    if fault == "missing":
        file.unlink()
    elif fault == "changed":
        file.write_text("0" * len(cache.POLICY_REV))
    elif fault == "renamed":
        file.rename(path / "example.txt")
    elif fault == "extra":
        (path / "extra.json").write_text("{}")
    elif fault == "pointer":
        file.write_text("version https://git-lfs.github.com/spec/v1\n")
    else:
        target = file.rename(path.parent / "linked")
        file.symlink_to(target)
    with pytest.raises(ValueError, match="Unexpected policy"):
        cache.verify_weights()


def test_download_is_checked_before_returning(cache, monkeypatch):
    def broken(**kwargs):
        fill(kwargs["local_dir"], "incorrect")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=broken)
    )
    with pytest.raises(ValueError, match=cache.ASSETS_REV):
        cache.fetch(assets_only=True)
