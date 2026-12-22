"""Exercise ASGI directly, including disk-backed jobs and optional simulation."""

import importlib
import sqlite3
import threading
from contextlib import closing

import pytest

from faultline_robotics import save
from faultline_robotics.cli import main
from faultline_robotics.demo import example
from faultline_robotics.jobs import MAX_JOBS, Jobs

pytest.importorskip("starlette")
pytest.importorskip("httpx")
from starlette.testclient import TestClient  # noqa: E402

from faultline_robotics.server import create_app  # noqa: E402

TOKEN = "test-token-for-a-single-workspace-fixture"
AUTH = {"Authorization": "Bearer " + TOKEN}
BODY = {"baseline": "baseline", "candidate": "next"}


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "recordings"
    save(example("clean"), path / "baseline")
    save(example("transient"), path / "next")
    return path


def service(root, **kwargs):
    app = create_app(root, root.parent / "history.sqlite3", **kwargs)
    return TestClient(app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50001))


def test_queue_and_persistent_history(root):
    with service(root) as client:
        page = client.get("/")
        assert "Faultline" in page.text
        assert "connect-src 'self'" in page.text
        assert page.headers["x-frame-options"] == "DENY"
        assert "Cache-Control" in page.headers
        assert client.get("/healthz").json()["status"] == "ok"
        listing = client.get("/api/recordings?limit=1").json()
        assert listing["total"] == 2 and len(listing["items"]) == 1
        assert client.get("/api/recordings?offset=1").json()["items"][0]["id"] == "next"
        assert client.get("/api/comparisons").json()["controllers"] == []
        assert client.post("/api/sweeps", json=BODY).status_code == 404
        submitted = client.post("/api/comparisons", json=BODY)
        assert submitted.status_code == 202
        key = submitted.json()["id"]
        assert client.get("/api/comparisons/" + key).json()["status"] in [
            "queued",
            "running",
            "complete",
        ]
        assert (
            client.post("/api/comparisons", json=dict(BODY, candidate="baseline")).status_code
            == 202
        )
    with service(root) as client:
        history = client.get("/api/comparisons").json()
        assert history["total"] == 2
        assert [i["verdict"] for i in history["items"]] == ["PASS", "FAIL"]
        assert all("report" not in i for i in history["items"])
        assert client.get("/api/comparisons?limit=1&offset=1").json()["items"][0]["id"] == key
        report = client.get("/api/comparisons/" + key).json()["report"]
        assert report["counts"]["regressed"] == 1
        assert str(root) not in str(report)
        assert client.get("/api/comparisons/other").status_code == 404
    assert not (root / "generated").exists()


def test_serve_authentication(root, monkeypatch, capsys):
    with service(root, token=TOKEN) as client:
        assert TOKEN not in client.get("/").text
        assert client.get("/healthz").status_code == 200
        assert client.get("/api/comparisons").status_code == 401
        assert client.post("/api/comparisons", json=BODY).status_code == 401
        assert (
            client.get("/api/recordings", headers={"Authorization": "Bearer nope"}).status_code
            == 401
        )
        assert client.get("/api/comparisons", headers=AUTH).status_code == 200
        assert client.post("/api/comparisons", headers=AUTH, json=BODY).status_code == 202
    with pytest.raises(ValueError):
        create_app(root, root.parent / "other.sqlite3", token="short")
    pytest.importorskip("uvicorn")
    monkeypatch.delenv("FAULTLINE_TOKEN", raising=False)
    assert main(["serve", "--root", str(root), "--host", "0.0.0.0"]) == 2
    assert "FAULTLINE_TOKEN" in capsys.readouterr().err
    called = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: called.update(kwargs))
    monkeypatch.setenv("FAULTLINE_TOKEN", TOKEN)
    assert main(["serve", "--root", str(root), "--host", "0.0.0.0"]) == 0
    assert called["host"] == "0.0.0.0" and not called["proxy_headers"]


def test_scope_methods_and_pagination(root):
    with service(root) as client:
        assert client.get("/", headers={"Host": "not-local.invalid"}).status_code == 403
        assert (
            client.post(
                "/api/comparisons", json=BODY, headers={"Sec-Fetch-Site": "cross-site"}
            ).status_code
            == 403
        )
        assert client.post("/api/comparisons", content=b"{}").status_code == 415
        assert client.post("/api/comparisons", json={"f": "x" * 5000}).status_code == 413
        assert (
            client.post(
                "/api/comparisons", content=b"{", headers={"Content-Type": "application/json"}
            ).status_code
            == 400
        )
        assert client.options("/api/comparisons").status_code == 405
        assert client.get("/api/recordings?limit=999").status_code == 400
        assert client.get("/api/comparisons?offset=-1").status_code == 400
        assert client.get("/api/comparisons?limit=x").status_code == 400
    app = create_app(root, root.parent / "history.sqlite3")
    with TestClient(app, base_url="http://localhost", client=("192.0.2.1", 50010)) as client:
        assert client.get("/api/recordings").status_code == 403


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"unknown": "policy"},
        dict(BODY, candidate="../elsewhere"),
        dict(BODY, baseline="/tmp"),
        dict(BODY, baseline="missing"),
        dict(BODY, min_pairs=0),
        dict(BODY, gate="pass"),
        dict(BODY, min_pairs=True),
        dict(BODY, candidate="linked"),
    ],
)
def test_reject_scope_errors(root, body):
    (root / "linked").symlink_to(root / "next")
    with service(root) as client:
        response = client.post("/api/comparisons", json=body)
        assert response.status_code == 400
        assert client.get("/api/comparisons").json()["total"] == 0


def test_worker_error_and_interrupted_recovery(root):
    (root / "empty").mkdir()
    with service(root) as client:
        key = client.post("/api/comparisons", json=dict(BODY, baseline="empty")).json()["id"]
    with service(root) as client:
        response = client.get("/api/comparisons/" + key).json()
        assert response["status"] == "error"
        assert "Empty" in response["error"]
        assert response["verdict"] is None
    with closing(sqlite3.connect(root.parent / "history.sqlite3")) as database:
        database.execute("UPDATE comparisons SET status='running'")
        database.commit()
    with service(root) as client:
        item = client.get("/api/comparisons/" + key).json()
        assert item["status"] == "error" and "Interrupted" in item["error"]


def test_simulation_opt_in(root):
    pytest.importorskip("mujoco")
    body = {"baseline": "clean", "candidate": "bump", "trials": 4, "seed": 0}
    with service(root, allow_sim=True) as client:
        assert "bump" in client.get("/api/comparisons").json()["controllers"]
        assert client.post("/api/sweeps", json=dict(body, trials=1001)).status_code == 400
        assert (
            client.post("/api/sweeps", json=dict(body, candidate="unknown")).status_code == 400
        )
        result = client.post("/api/sweeps", json=body)
        assert result.status_code == 202
    with service(root) as client:
        data = client.get("/api/comparisons/" + result.json()["id"]).json()
        assert data["progress"] == data["report"]["paired"] == 4
        assert data["report"]["counts"]["regressed"] > 0
        assert data["output"].startswith("generated/")
        assert (root / data["output"] / "sweep.json").exists()


def test_bounded_queue(root, monkeypatch):
    jobs_module = importlib.import_module("faultline_robotics.jobs")
    event = threading.Event()
    normal = jobs_module.compare

    def slow(*args, **kwargs):
        assert event.wait(timeout=12)
        return normal(*args, **kwargs)

    monkeypatch.setattr(jobs_module, "compare", slow)
    with service(root) as client:
        try:
            for _ in range(MAX_JOBS):
                assert client.post("/api/comparisons", json=BODY).status_code == 202
            assert client.post("/api/comparisons", json=BODY).status_code == 429
        finally:
            event.set()


def test_worker_limits(root):
    with pytest.raises(ValueError):
        Jobs(root, root.parent / "x.db", workers=0)


def test_history_cannot_cross_workspace_roots(root):
    with service(root) as client:
        assert client.post("/api/comparisons", json=BODY).status_code == 202
    other = root.parent / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="another workspace"), service(other):
        pass
