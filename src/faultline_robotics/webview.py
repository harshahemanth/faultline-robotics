"""Render the same local assets as a portable report or a workspace client."""

import base64
import json
from importlib.resources import files
from pathlib import Path

_ASSETS = files(__package__) / "web"
MAX_CLIP = 25 * 1024 * 1024


def _clip(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".mp4":
        raise ValueError("Choose a regular .mp4 file")
    if path.stat().st_size > MAX_CLIP:
        raise ValueError("The clip must be at most 25 MiB")
    content = path.read_bytes()
    if content[4:8] != b"ftyp" or len(content) < 16:
        raise ValueError("Expected an MP4 file with a file type box")
    return {"name": path.name, "video": base64.b64encode(content).decode("ascii")}


def standalone(report=None, *, clip=None, example=None):
    """No external scripts, fonts or network requests in an offline report."""
    page = (_ASSETS / "index.html").read_text(encoding="utf-8")
    for key, asset in (
        ("BRAND", "wordmark.svg"),
        ("STYLES", "styles.css"),
        ("APP", "app.js"),
    ):
        page = page.replace(f"<!--{key}-->", (_ASSETS / asset).read_text(encoding="utf-8"))
    page = page.replace("CONNECT_POLICY", "'none'" if report is not None else "'self'")
    payload = {"report": report, "clip": _clip(clip) if clip else None}
    if example is not None:
        if report is None or clip is not None:
            raise ValueError("The example switcher needs a standalone report without a clip")
        payload["example"] = example
    # Script data is parsed as HTML before JS. Never allow a literal closing tag.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return page.replace("<!--DATA-->", data.replace("<", "\\u003c"))
