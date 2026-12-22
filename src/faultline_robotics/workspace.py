"""Directory capabilities shared by the local agent and the evaluation service."""

import re
from pathlib import Path
from uuid import uuid4

from .compare import is_episode
from .evidence import check_files

_PART = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_. -]{0,127}")


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Select an existing workspace directory")

    def resolve(self, name, *, recording=False):
        """Names are workspace-relative identifiers, never URLs, globs or shell syntax."""
        if not isinstance(name, str) or not name or len(name) > 512 or name.count("/") > 11:
            raise ValueError("Invalid workspace identifier")
        path = self.root
        for part in name.split("/"):
            if not _PART.fullmatch(part) or part.endswith((" ", ".")):
                raise ValueError("Use a relative workspace identifier")
            path = path / part
            if path.is_symlink() or not path.is_dir():
                raise ValueError("Unknown workspace identifier or symbolic link")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Outside the workspace")
        check_files(path)
        if recording and not is_episode(path):
            raise ValueError("Select a recording, not a suite")
        return path

    def inventory(self, *, offset=0, limit=100):
        """List only recordings, suites and saved tests, ignoring hidden or linked files."""
        if (
            type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= 500
        ):
            raise ValueError("Invalid pagination")
        items = []

        def visit(directory, depth):
            if depth > 12:
                return
            children = sorted(
                p
                for p in directory.iterdir()
                if _PART.fullmatch(p.name) and not p.is_symlink() and p.is_dir()
            )
            if directory != self.root and children and all(is_episode(p) for p in children):
                items.append(
                    {
                        "kind": "suite",
                        "id": directory.relative_to(self.root).as_posix(),
                        "cases": len(children),
                    }
                )
            for p in children:
                key = p.relative_to(self.root).as_posix()
                try:
                    self.resolve(key)
                except ValueError:
                    continue
                if is_episode(p):
                    items.append({"kind": "recording", "id": key})
                elif (p / "start.json").is_file():
                    items.append({"kind": "test", "id": key})
                else:
                    visit(p, depth + 1)

        visit(self.root, 1)
        return {"items": items[offset : offset + limit], "total": len(items), "offset": offset}

    def output(self):
        folder = self.root / "generated"
        folder.mkdir(mode=0o700, exist_ok=True)
        parent = self.resolve("generated")
        name = uuid4().hex
        return parent / name, f"generated/{name}"
