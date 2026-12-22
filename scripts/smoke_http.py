"""Check the real container API on CI's fresh, disposable workspace."""

import json
import os
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ORIGIN = "http://127.0.0.1:8765"
BASE = ORIGIN + "/api/"


def wait_ready():
    # Docker can accept and then reset a connection before the server listens.
    # Retry only the health probe, never an authenticated request or a sweep.
    deadline = time.monotonic() + 30
    while True:
        try:
            with urlopen(ORIGIN + "/healthz", timeout=2) as response:
                if json.load(response).get("status") != "ok":
                    raise RuntimeError("Unexpected dashboard health response")
                return
        except HTTPError as exc:
            exc.close()
            if exc.code not in {502, 503, 504}:
                raise
            last_error = exc
        except (ConnectionError, TimeoutError, URLError, IncompleteRead) as exc:
            last_error = exc
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "Dashboard did not become ready within 30 seconds"
            ) from last_error
        time.sleep(0.25)


def request(endpoint, body=None):
    headers = {
        "Authorization": "Bearer " + os.environ["FAULTLINE_TOKEN"],
        "Content-Type": "application/json",
    }
    data = json.dumps(body).encode() if body else None
    with urlopen(Request(BASE + endpoint, data=data, headers=headers), timeout=10) as response:
        return json.load(response)


def main():
    wait_ready()
    try:
        with urlopen(BASE + "comparisons", timeout=5):
            raise RuntimeError("Unexpected anonymous API access")
    except HTTPError as exc:
        exc.close()
        if exc.code != 401:
            raise
    job = request("sweeps", {"baseline": "bump", "candidate": "clean", "trials": 3})
    for _ in range(50):
        result = request("comparisons/" + job["id"])
        if result["status"] in {"complete", "error"}:
            if result["verdict"] != "PASS" or result["report"]["paired"] != 3:
                raise RuntimeError("No complete, passing result")
            print("Checked three fresh pairs")
            return
        time.sleep(0.2)
    raise RuntimeError("Simulation timed out")


if __name__ == "__main__":
    main()
