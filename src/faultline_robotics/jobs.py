"""One bounded worker for a single trusted workspace. SQLite retains finished reports."""

import hashlib
import json
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import BoundedSemaphore
from uuid import uuid4

from . import sweep
from .compare import MAX_CASES, compare
from .workspace import Workspace

logger = logging.getLogger(__name__)
COLUMNS = "id, created_at, kind, baseline, candidate, gate, min_pairs, seed, progress, output, status, verdict, error"
MAX_JOBS = 8


class Busy(Exception):
    """The local worker and its pending queue are full."""


class Jobs:
    def __init__(self, root, db, *, workers=2, allow_sim=False):
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("workers must be between 1 and 16")
        self.workspace = Workspace(root)
        workspace_id = hashlib.sha256(str(self.workspace.root).encode()).hexdigest()
        self.db = Path(db) if db else Path("runs") / f"faultline-{workspace_id[:12]}.sqlite3"
        if self.db.is_symlink():
            raise ValueError("Select a regular database file")
        self.workers = workers
        self.allow_sim = allow_sim
        self.slots = BoundedSemaphore(MAX_JOBS)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="faultline")
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS workspace (id TEXT NOT NULL)")
            old = c.execute("SELECT id FROM workspace").fetchone()
            if old is None:
                c.execute("INSERT INTO workspace VALUES (?)", (workspace_id,))
            elif old[0] != workspace_id:
                raise ValueError(
                    "This history belongs to another workspace. Choose a different --db file"
                )
            c.execute("""CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,
                baseline TEXT NOT NULL, candidate TEXT NOT NULL, gate TEXT NOT NULL,
                min_pairs INTEGER NOT NULL, seed INTEGER, progress INTEGER DEFAULT 0,
                output TEXT, status TEXT NOT NULL, verdict TEXT, error TEXT, report TEXT)""")
            # Replaying a job can execute a simulation twice against changed inputs.
            c.execute("""UPDATE comparisons SET status='error', error='Interrupted. Start a new comparison.'
                         WHERE status IN ('queued','running')""")

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.db, timeout=10)) as c:
            c.row_factory = sqlite3.Row
            with c:
                yield c

    def close(self):
        self.pool.shutdown(wait=True)

    def history(self, limit, offset):
        with self.connect() as c:
            return {
                "items": [
                    dict(row)
                    for row in c.execute(
                        f"SELECT {COLUMNS} FROM comparisons ORDER BY rowid DESC LIMIT ? OFFSET ?",
                        (limit, offset),
                    )
                ],
                "total": c.execute("SELECT COUNT(*) FROM comparisons").fetchone()[0],
            }

    def get(self, key):
        with self.connect() as c:
            row = c.execute("SELECT * FROM comparisons WHERE id=?", (key,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        if item["report"] is not None:
            item["report"] = json.loads(item["report"])
        return item

    def submit(self, kind, body):
        if kind not in ("comparison", "sweep"):
            raise ValueError("Unsupported job")
        common = {"baseline", "candidate", "gate"}
        if kind == "sweep" and not self.allow_sim:
            raise ValueError("Simulation disabled")
        fields = common | ({"trials", "seed"} if kind == "sweep" else {"min_pairs"})
        if (
            not isinstance(body, dict)
            or set(body) - fields
            or not {"baseline", "candidate"} <= body.keys()
        ):
            raise ValueError("Choose a baseline and candidate and use supported options")
        a, b = body["baseline"], body["candidate"]
        gate = body.get("gate", "all")
        if gate not in ("all", "regressions"):
            raise ValueError("Choose an all or regressions gate")
        seed = None
        if kind == "sweep":
            minimum, seed = body.get("trials", 10), body.get("seed", 0)
            sweep.validate(a, b, minimum, seed)
        else:
            for arg in (a, b):
                self.workspace.resolve(arg)
            minimum = body.get("min_pairs", 1)
            if type(minimum) is not int or not 1 <= minimum <= MAX_CASES:
                raise ValueError(f"min_pairs must be between 1 and {MAX_CASES}")
        if not self.slots.acquire(blocking=False):
            raise Busy
        key = uuid4().hex
        try:
            with self.connect() as c:
                c.execute(
                    """INSERT INTO comparisons
                    (id,created_at,kind,baseline,candidate,gate,min_pairs,seed,status)
                    VALUES (?,?,?,?,?,?,?,?,'queued')""",
                    (key, datetime.now(UTC).isoformat(), kind, a, b, gate, minimum, seed),
                )
            self.pool.submit(self._execute, key, kind, a, b, gate, minimum, seed)
        except Exception:
            self.slots.release()
            raise
        return {"id": key, "status": "queued"}

    def _execute(self, key, kind, a, b, gate, minimum, seed):
        def progress(value):
            if value == minimum or value % 10 == 0:
                with self.connect() as c:
                    c.execute("UPDATE comparisons SET progress=? WHERE id=?", (value, key))

        try:
            with self.connect() as c:
                c.execute("UPDATE comparisons SET status='running' WHERE id=?", (key,))
            if kind == "sweep":
                target, name = self.workspace.output()
                with self.connect() as c:
                    c.execute("UPDATE comparisons SET output=? WHERE id=?", (name, key))
                left, right = sweep.run_sweep(
                    a, b, target, trials=minimum, seed=seed, progress=progress
                )
            else:
                left, right = self.workspace.resolve(a), self.workspace.resolve(b)
            result = compare(left, right, gate=gate, min_pairs=minimum, workers=self.workers)
            result["labels"] = {"baseline": a, "candidate": b}
            text = json.dumps(result, allow_nan=False, separators=(",", ":"))
            with self.connect() as c:
                c.execute(
                    """UPDATE comparisons SET status='complete',progress=?,verdict=?,report=?
                             WHERE id=?""",
                    (result["total"], result["verdict"], text, key),
                )
        except Exception as exc:
            logger.exception("Comparison %s failed", key)
            message = (
                str(exc)
                if type(exc) is ValueError
                else "Evaluation failed. Check the server log."
            )
            with self.connect() as c:
                c.execute(
                    "UPDATE comparisons SET status='error', error=? WHERE id=?",
                    (message[:240], key),
                )
        finally:
            self.slots.release()
