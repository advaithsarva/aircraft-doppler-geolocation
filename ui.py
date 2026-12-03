#!/usr/bin/env python3
"""Native ZERO UI Research Workbench for aircraft-doppler-geolocation (stdlib http.server).

Usage:
    python ui.py --port 8000 --no-browser

Wired directly to doppler_geo.experiment, doppler_geo.audio, doppler_geo.detection,
doppler_geo.cli, and the saved measured benchmark JSONs under benchmarks/.
"""
import argparse
import base64
import json
import mimetypes
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

# Avoid Windows sandbox registry PermissionError inside mimetypes.
mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".wav": "audio/wav",
}

_STATE_LOCK = threading.Lock()
_LAST_AUDIO: bytes | None = None
_LAST_REPORT: bytes | None = None


def _load_benchmarks() -> dict:
    measured_path = ROOT / "benchmarks" / "measured-results.json"
    review_path = ROOT / "benchmarks" / "review-results.json"
    measured = json.loads(measured_path.read_text(encoding="utf-8")) if measured_path.is_file() else {}
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}
    configs = sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "configs").glob("*.json")) if (ROOT / "configs").is_dir() else []
    return {
        "measured_cases": measured.get("audio_recovery_cases", []),
        "environment": measured.get("environment", {}),
        "review_summary": {k: v for k, v in review.items() if not isinstance(v, list) or len(v) <= 20},
        "configs": configs,
    }


def _run_synthetic_experiment(snr_db: float, held_out: bool) -> dict:
    global _LAST_AUDIO, _LAST_REPORT
    from doppler_geo.experiment import run_experiment

    snr_val = max(-20.0, min(20.0, float(snr_db)))
    with TemporaryDirectory() as temp:
        result = run_experiment(temp, snr_db=snr_val, held_out=bool(held_out))
        audio_path = Path(temp) / "synthetic.wav"
        report_path = Path(temp) / "report.html"
        audio_bytes = audio_path.read_bytes() if audio_path.is_file() else None
        report_bytes = report_path.read_bytes() if report_path.is_file() else None
    with _STATE_LOCK:
        _LAST_AUDIO = audio_bytes
        _LAST_REPORT = report_bytes

    clean_candidates = []
    for c in result.get("candidates", []):
        row = {k: v for k, v in c.items() if k not in ("components", "cpa")}
        clean_candidates.append(row)

    return {
        "experiment": result.get("experiment", {}),
        "candidates": clean_candidates[:20],
        "evaluations": result.get("evaluations"),
        "runtime_s": result.get("runtime_s"),
        "warnings": result.get("warnings", []),
        "has_audio": audio_bytes is not None,
        "has_report": report_bytes is not None,
    }


def _run_local_search(config_rel: str) -> dict:
    from doppler_geo.cli import run_config

    cfg = (ROOT / config_rel).resolve()
    if not cfg.is_file():
        raise FileNotFoundError(f"Config not found: {config_rel}")
    result = run_config(str(cfg))
    clean_candidates = [
        {k: v for k, v in c.items() if k not in ("components", "cpa")}
        for c in result.get("candidates", [])
    ]
    return {
        "config": config_rel,
        "candidates": clean_candidates[:20],
        "warnings": result.get("warnings", []),
        "evaluations": result.get("evaluations"),
        "runtime_s": result.get("runtime_s"),
    }


def _annotate_audio(filename: str, b64_data: str, low_hz: float, high_hz: float) -> dict:
    import numpy as np
    from doppler_geo.audio.processing import load_audio, spectrogram
    from doppler_geo.detection.tracking import detect_events, track_ridge

    raw = base64.b64decode(b64_data)
    ext = Path(filename or "recording.wav").suffix.lower() or ".wav"
    if ext not in (".wav", ".flac"):
        raise ValueError("Upload a .wav or .flac audio file.")
    with TemporaryDirectory() as temp:
        p = Path(temp) / ("recording" + ext)
        p.write_bytes(raw)
        audio, fs = load_audio(p)
        spec = spectrogram(audio, fs)
        proposals = detect_events(spec)
        ridge = None
        ridge_quality = None
        ridge_error = None
        try:
            event, quality = track_ridge(spec, (float(low_hz), float(high_hz)))
            ridge = event.to_dict()
            ridge_quality = float(quality) if isinstance(quality, (int, float)) else quality
        except Exception as exc:
            ridge_error = str(exc)

    # Downsample waveform to <= 400 points for crisp SVG rendering
    step = max(1, len(audio) // 400)
    wave_t = (np.arange(0, len(audio), step) / float(fs)).tolist()
    wave_y = audio[::step].astype(float).tolist()

    return {
        "sample_rate": int(fs),
        "duration_s": round(len(audio) / float(fs), 3),
        "waveform": {"t": [round(x, 4) for x in wave_t], "y": [round(y, 5) for y in wave_y]},
        "proposals": proposals[:20] if isinstance(proposals, list) else proposals,
        "ridge": ridge,
        "ridge_quality": ridge_quality,
        "ridge_error": ridge_error,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: dict):
        self._send(code, json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (UI_DIR / "index.html").read_bytes(), _MIME[".html"])
        elif path == "/app.js":
            self._send(200, (UI_DIR / "app.js").read_bytes(), _MIME[".js"])
        elif path == "/api/health":
            self._send_json(200, {"ok": True, "service": "aircraft-doppler-geolocation"})
        elif path == "/api/overview":
            try:
                self._send_json(200, _load_benchmarks())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
        elif path == "/api/last-audio":
            with _STATE_LOCK:
                data = _LAST_AUDIO
            if not data:
                self._send_json(404, {"error": "Run a synthetic experiment first."})
            else:
                self._send(200, data, _MIME[".wav"])
        elif path == "/api/last-report":
            with _STATE_LOCK:
                data = _LAST_REPORT
            if not data:
                self._send_json(404, {"error": "Run a synthetic experiment first."})
            else:
                self._send(200, data, _MIME[".html"])
        else:
            self._send_json(404, {"error": f"not found: {path}"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 25_000_000:
                self._send_json(413, {"error": "Payload too large (max 25 MB)."})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        if path == "/api/experiment":
            # Bad input is the caller's error (400), not a server fault (500).
            try:
                snr_db = float(payload.get("snr_db", -5))
                if snr_db != snr_db:  # NaN
                    raise ValueError
            except (TypeError, ValueError):
                self._send_json(400, {"error": "snr_db must be a number (clamped to -20..20 dB)"})
                return
            try:
                res = _run_synthetic_experiment(
                    snr_db,
                    bool(payload.get("held_out", False)),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
        elif path == "/api/local-search":
            try:
                cfg = str(payload.get("config_path", "configs/local.example.json")).strip()
                res = _run_local_search(cfg)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
        elif path == "/api/annotate":
            try:
                if not payload.get("authorized"):
                    self._send_json(400, {"error": "Confirm recording authorization before analyzing."})
                    return
                res = _annotate_audio(
                    str(payload.get("filename", "recording.wav")),
                    str(payload.get("audio_base64", "")),
                    float(payload.get("low_hz", 100)),
                    float(payload.get("high_hz", 350)),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
        else:
            self._send_json(404, {"error": f"not found: {path}"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aircraft Doppler Geolocation Workbench (ZERO UI)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Aircraft Doppler Geolocation Workbench listening on {url}", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
