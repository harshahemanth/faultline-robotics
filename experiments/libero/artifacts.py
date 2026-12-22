"""Fetch fixed public model and scene snapshots. No account or token required."""

import argparse
import hashlib
from pathlib import Path

POLICY = "lerobot/smolvla_libero"
POLICY_REV = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
ASSETS = "lerobot/libero-assets"
ASSETS_REV = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
WEIGHTS_SHA = "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8"
ROOT = Path("/cache")
POLICY_DIR = ROOT / POLICY_REV
BACKBONE_DIR = ROOT / BACKBONE_REV
ASSET_DIR = ROOT / ".cache/libero/assets"

# SHA-256 of the sorted sha256sum lines for the files selected at each revision.
# Git LFS publishes the SHA-256 of the full file in the pointer.
SNAPSHOTS = {
    POLICY_REV: "251d2ca493c344f67105a2606bf9b92b610747fe959cd520cd9aa570a9c8138f",
    BACKBONE_REV: "467547eb46234e40d7d74d594a1e568e58160014a91061f562e246ee5f5633c2",
    ASSETS_REV: "8b717f2de9b36cecd305e29eefbce38614e14aa4920193a33fcb3d11dc5cc139",
}


def snapshot_matches(directory, revision):
    """Require the pinned filenames and file contents, even for a warm cache."""
    if not directory.is_dir():
        return False
    digest = hashlib.sha256()
    paths = []
    for path in directory.rglob("*"):
        rel = path.relative_to(directory)
        if rel.parts[0] == ".cache" or rel.name in (".gitattributes", ".DS_Store"):
            continue
        if path.is_symlink():
            return False
        if path.is_file():
            paths.append(rel.as_posix())
    for name in sorted(paths):
        with (directory / name).open("rb") as source:
            sha = hashlib.file_digest(source, "sha256").hexdigest()
        digest.update(f"{sha}  {name}\n".encode())
    return digest.hexdigest() == SNAPSHOTS[revision]


def verify_weights():
    if not snapshot_matches(POLICY_DIR, POLICY_REV):
        raise ValueError("Unexpected policy weights, normalization tensors or configuration")


def fetch(*, assets_only=False):
    for name, revision, directory, kind, patterns in [
        (POLICY, POLICY_REV, POLICY_DIR, "model", ["*.json", "*.safetensors"]),
        # The policy supplies all weights. Load the VLM config and tokenizer only.
        (BACKBONE, BACKBONE_REV, BACKBONE_DIR, "model", ["*.json", "*.txt"]),
        (ASSETS, ASSETS_REV, ASSET_DIR, "dataset", None),
    ]:
        if assets_only and kind == "model":
            continue
        if snapshot_matches(directory, revision):
            print(f"Verified local snapshot of {name} at {revision}")
            continue
        from huggingface_hub import snapshot_download

        print(f"Fetching {name} at {revision}")
        snapshot_download(
            repo_id=name,
            revision=revision,
            repo_type=kind,
            local_dir=directory,
            token=False,
            allow_patterns=patterns,
            max_workers=4,
        )
        if not snapshot_matches(directory, revision):
            raise ValueError(f"Unexpected files for {name} at {revision}")
        print(f"Verified {name} at {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true")
    fetch(assets_only=parser.parse_args().assets_only)
