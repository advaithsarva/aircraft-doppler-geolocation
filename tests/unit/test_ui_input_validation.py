"""Regression test: the aircraft-doppler-geolocation workbench answers bad input with HTTP 400.

Phase D finding (2026-12-03): POST /api/experiment {"snr_db": "loud"} returned 500 ("could not convert string to float").
Starts the real ui.Handler on a free loopback port. Standard library and plain
asserts only, so it runs under pytest or as `python tests/unit/test_ui_input_validation.py`.
"""
import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("workbench_ui", ROOT / "ui.py")
ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui)

PATH = '/api/experiment'
BAD = [{'snr_db': 'loud'}, {'snr_db': None}, {'snr_db': 'NaN'}]
GOOD = {'snr_db': -5, 'held_out': False}


def _post(base, body):
    req = urllib.request.Request(base + PATH, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d" % server.server_address[1]


def test_bad_input_is_400():
    server, base = _serve()
    try:
        for body in BAD:
            status, data = _post(base, body)
            assert status == 400 and data.get("error"), (body, status, data)
    finally:
        server.shutdown()
        server.server_close()


def test_good_input_still_works():
    # The good path renders a Plotly figure; plotly is the optional "app" extra (pyproject.toml).
    import pytest
    pytest.importorskip("plotly", reason="plotly (the optional 'app' extra) is not installed")
    server, base = _serve()
    try:
        status, data = _post(base, GOOD)
        assert status == 200, (GOOD, status, data)
        assert isinstance(data, dict) and not data.get("error"), data
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    test_bad_input_is_400()
    print("PASS test_bad_input_is_400")
    if importlib.util.find_spec("plotly") is None:
        print("SKIP test_good_input_still_works (plotly not installed)")
    else:
        test_good_input_still_works()
        print("PASS test_good_input_still_works")
