"""Exercise the CI probe without a Docker daemon or a listening socket."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import smoke_http

    monkeypatch.setenv("FAULTLINE_TOKEN", "fixture")
    monkeypatch.setattr(smoke_http, "time", Mock(monotonic=Mock(return_value=0)))
    monkeypatch.setattr(smoke_http, "urlopen", Mock())
    return smoke_http


def http_error(code):
    return HTTPError("http://127.0.0.1:8765/", code, "fixture", {}, BytesIO())


def test_resets_during_startup_do_not_repeat_the_sweep(probe):
    probe.urlopen.side_effect = [
        ConnectionResetError(),
        URLError(ConnectionRefusedError()),
        http_error(503),
        BytesIO(b'{"status":"ok"}'),
        http_error(401),
        BytesIO(b'{"id":"example"}'),
        BytesIO(b'{"status":"complete","verdict":"PASS","report":{"paired":3}}'),
    ]
    probe.main()
    calls = [call.args[0] for call in probe.urlopen.call_args_list]
    assert calls[:4] == [probe.ORIGIN + "/healthz"] * 4
    assert calls[4] == probe.BASE + "comparisons"
    assert [(r.get_method(), r.full_url) for r in calls[5:]] == [
        ("POST", probe.BASE + "sweeps"),
        ("GET", probe.BASE + "comparisons/example"),
    ]


def test_startup_timeout_preserves_the_last_connection_error(probe):
    probe.time.monotonic.side_effect = [0, 1, 30]
    probe.urlopen.side_effect = [ConnectionResetError(), TimeoutError()]
    with pytest.raises(RuntimeError, match="30 seconds") as error:
        probe.main()
    assert isinstance(error.value.__cause__, TimeoutError)
    assert probe.urlopen.call_count == 2


def test_wrong_health_endpoint_fails_immediately(probe):
    probe.urlopen.side_effect = http_error(404)
    with pytest.raises(HTTPError, match="404"):
        probe.main()
    probe.urlopen.assert_called_once()


def test_invalid_health_status_fails_immediately(probe):
    probe.urlopen.return_value = BytesIO(b'{"status":"error"}')
    with pytest.raises(RuntimeError, match="health response"):
        probe.main()
    probe.urlopen.assert_called_once()


def test_sweep_connection_error_is_not_retried(probe):
    probe.urlopen.side_effect = [
        BytesIO(b'{"status":"ok"}'),
        http_error(401),
        ConnectionResetError(),
    ]
    with pytest.raises(ConnectionResetError):
        probe.main()
    assert probe.urlopen.call_count == 3
