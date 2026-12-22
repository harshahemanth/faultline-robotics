"""Single-process ASGI service for one team-owned, trusted directory."""

import json
import os
import re
import secrets
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from .controllers import CONTROLLERS
from .jobs import Busy, Jobs
from .sweep import MAX_TRIALS
from .webview import standalone

LOOPBACK = ("localhost", "127.0.0.1", "::1")


def _error(status, message):
    return JSONResponse({"error": message}, status_code=status)


def _page(request):
    params = request.query_params
    limit = int(params.get("limit", 100))
    offset = int(params.get("offset", 0))
    if not 1 <= limit <= 500 or not 0 <= offset < 2**31:
        raise ValueError
    return {"limit": limit, "offset": offset}


def create_app(root, db, *, token=None, workers=2, allow_sim=False):
    if token is not None and not re.fullmatch(r"[!-~]{32,256}", token):
        raise ValueError(
            "FAULTLINE_TOKEN must contain 32 to 256 printable ASCII characters without spaces"
        )
    if allow_sim:
        import mujoco  # noqa: F401

    @asynccontextmanager
    async def lifespan(app):
        jobs = Jobs(root, db, workers=workers, allow_sim=allow_sim)
        app.state.jobs = jobs
        try:
            yield
        finally:
            await run_in_threadpool(jobs.close)

    async def protect(request, call_next):
        if not token:
            host = request.headers.get("host", "").lower()
            if not re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?", host):
                return _error(403, "Use a loopback host")
            if request.client and request.client.host not in LOOPBACK:
                return _error(403, "Loopback clients only")
        if request.scope["path"].startswith("/api/"):
            if token and not secrets.compare_digest(
                request.headers.get("authorization", "").encode("latin-1"),
                ("Bearer " + token).encode("ascii"),
            ):
                return _error(401, "A valid bearer token is required")
            if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
                return _error(403, "Use a same-origin request")
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
            }
        )
        return response

    page = standalone()

    async def index(request):
        return HTMLResponse(page)

    async def health(request):
        return JSONResponse({"status": "ok"})

    def inventory(request):
        try:
            return JSONResponse(request.app.state.jobs.workspace.inventory(**_page(request)))
        except ValueError:
            return _error(400, "Invalid pagination")

    def history(request):
        try:
            data = request.app.state.jobs.history(**_page(request))
            data["controllers"] = list(CONTROLLERS) if allow_sim else []
            data["max_trials"] = MAX_TRIALS if allow_sim else 0
            return JSONResponse(data)
        except ValueError:
            return _error(400, "Invalid pagination")

    def detail(request):
        name = request.path_params["job"]
        item = request.app.state.jobs.get(name) if re.fullmatch(r"[a-f0-9]{32}", name) else None
        return JSONResponse(item) if item else _error(404, "Unknown comparison")

    async def submit(request):
        if (
            request.headers.get("content-type", "").split(";")[0].strip().lower()
            != "application/json"
        ):
            return _error(415, "Use application/json")
        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > 4096:
                return _error(413, "Request too large")
            buf.extend(chunk)
        try:
            data = json.loads(buf.decode("utf-8"))
        except (ValueError, RecursionError):
            return _error(400, "Invalid JSON")
        kind = "sweep" if request.scope["path"].endswith("/sweeps") else "comparison"
        try:
            new = await run_in_threadpool(request.app.state.jobs.submit, kind, data)
            return JSONResponse(new, status_code=202)
        except ValueError as error:
            return _error(400, str(error))
        except Busy:
            return _error(429, "Queue full. Try again after a job finishes.")

    routes = [
        Route("/", index),
        Route("/healthz", health),
        Route("/api/recordings", inventory),
        Route("/api/comparisons", history),
        Route("/api/comparisons", submit, methods=["POST"]),
        Route("/api/comparisons/{job}", detail),
    ]
    if allow_sim:
        routes.append(Route("/api/sweeps", submit, methods=["POST"]))
    return Starlette(
        routes=routes,
        lifespan=lifespan,
        middleware=[Middleware(BaseHTTPMiddleware, dispatch=protect)],
    )


def serve(args):
    import uvicorn

    token = os.environ.get("FAULTLINE_TOKEN")
    if args.host.lower() not in LOOPBACK and not token:
        raise ValueError("Set FAULTLINE_TOKEN before binding outside loopback")
    if not 1 <= args.port <= 65535:
        raise ValueError("Expected a valid TCP port")
    app = create_app(
        args.root, args.db, token=token, workers=args.workers, allow_sim=args.allow_sim
    )
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, workers=1)
