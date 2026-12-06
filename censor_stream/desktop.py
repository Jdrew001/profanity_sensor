"""Windows desktop controls for the live engine and local media player."""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from pathlib import Path
import threading
import time
import webbrowser

import numpy as np
import sounddevice as sd

from . import config
from .__main__ import _build_parser, _resolve_options
from .utils import CABLE_CAPTURE, CABLE_PLAYBACK, HEADSET


class Desktop:
    def __init__(self, tab="live", media_path=None, *, start_system=False):
        self._tab = tab
        self._initial_file = media_path
        self._start_system = start_system and tab == "live"
        self._lock = threading.RLock()
        self._media_lock = threading.Lock()
        self._phase = "idle"
        self._error = ""
        self._loop = None
        self._worker = None
        self._closing = False
        self._started = None
        self._elapsed = 0
        self._detections = 0
        self._latency = None
        self._levels = deque(maxlen=440)
        self._server = None
        self._window = None

    def devices(self):
        try:
            host = next((h for h in sd.query_hostapis() if h["name"] == "Windows WASAPI"), None)
            devices = [(i, sd.query_devices(i)) for i in host["devices"]] if host else []
        except sd.PortAudioError:
            host, devices = None, []
        render = [(i, d["name"]) for i, d in devices if d["max_output_channels"]]
        outputs = [{"id": i, "name": name} for i, name in render if CABLE_PLAYBACK not in name.lower()]
        capture = [d["name"].lower() for _, d in devices if d["max_input_channels"]]
        default = host["default_output_device"] if host else None
        preferred = next((o["id"] for o in outputs if HEADSET in o["name"].lower()), default)
        if not any(o["id"] == preferred for o in outputs):
            preferred = outputs[0]["id"] if outputs else None
        return {"outputs": outputs, "preferred": preferred,
                "cable": any(CABLE_CAPTURE in n for n in capture) and len(render) > len(outputs),
                "mic": any(CABLE_CAPTURE not in n for n in capture)}

    def bootstrap(self):
        media = None
        error = ""
        if self._initial_file:
            try:
                media = self._open_media(self._initial_file)
            except Exception as exc:
                error = str(exc)
            self._initial_file = None
        devices = self.devices()
        with self._lock:
            if self._start_system:
                self._start_system = False
                if devices["cable"] and devices["preferred"] is not None:
                    self.start_filter("system", devices["preferred"])
        return {"tab": self._tab, "devices": devices, "media": media, "error": error}

    def state(self):
        with self._lock:
            if self._loop is not None:
                self._detections = self._loop._spotter.detections
                delays = list(self._loop._delay_ms)
                if delays:
                    self._latency = round(float(np.percentile(delays, 95)))
            elapsed = time.monotonic() - self._started if self._started else self._elapsed
            return {"phase": self._phase, "error": self._error, "elapsed": int(elapsed),
                    "detections": self._detections, "latency": self._latency,
                    "levels": list(self._levels)}

    def start_filter(self, source, output):
        if source not in ("system", "mic"):
            raise ValueError("Choose desktop audio or a microphone.")
        parser = _build_parser()
        argv = ["--profile", "windows-live", "--source", source]
        if output is not None:
            argv += ["--output-id", str(int(output))]
        args = _resolve_options(parser, parser.parse_args(argv))
        with self._lock:
            if self._phase != "idle" or self._closing:
                return
            self._phase, self._error = "starting", ""
            self._levels.clear()
            self._latency, self._detections, self._elapsed = None, 0, 0
            self._worker = threading.Thread(target=self._run, args=(args,), name="live-filter")
            self._worker.start()

    def _run(self, args):
        initialized = ctypes.windll.ole32.CoInitializeEx(None, 2) in (0, 1)
        try:
            from .processor import CensorLoop
            loop = CensorLoop(args)
            with self._lock:
                if self._phase == "stopping" or self._closing:
                    return
                self._loop = loop
            def ready():
                with self._lock:
                    if self._phase == "starting":
                        self._phase, self._started = "running", time.monotonic()
            loop.run(on_ready=ready, on_level=lambda t, peak: self._levels.append((t, peak)))
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            with self._lock:
                self.state()
                if self._started is not None:
                    self._elapsed = time.monotonic() - self._started
                self._started, self._loop, self._phase = None, None, "idle"
            if initialized:
                ctypes.windll.ole32.CoUninitialize()

    def stop_filter(self):
        with self._lock:
            if self._phase in ("starting", "running"):
                self._phase = "stopping"
                if self._loop is not None:
                    self._loop.stop()

    def driver_website(self):
        webbrowser.open("https://vb-audio.com/Cable/")

    def choose_media(self):
        import webview
        selected = self._window.create_file_dialog(
            webview.FileDialog.OPEN, allow_multiple=False,
            file_types=("Audio and video (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.mp3;*.wav;*.m4a;*.flac;*.ogg)",
                        "All files (*.*)"),
        )
        return self._open_media(Path(selected[0])) if selected else None

    def _open_media(self, path):
        from .player import media_server
        with self._media_lock:
            if self._closing:
                return None
            server, url, kind = media_server(path, "base.en", "cpu", config.CENSOR_PAD_S * 1000)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self._close_media()
            self._server = server
            return {"name": path.name, "kind": kind, "url": url + "/play.mp4"}

    def _close_media(self):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def _close(self, *_):
        with self._lock:
            self._closing = True
            self.stop_filter()
            worker = self._worker
        if worker is not None:
            worker.join()
        with self._media_lock:
            self._close_media()


def main(argv, *, start_system=False):
    import webview

    parser = argparse.ArgumentParser(prog="censor-stream gui")
    parser.add_argument("--media", action="store_true")
    parser.add_argument("file", nargs="?", type=Path)
    opts = parser.parse_args(argv)
    app = Desktop("media" if opts.media or opts.file else "live", opts.file, start_system=start_system)
    entry = Path(__file__).with_name("ui") / "index.html"
    window = webview.create_window("Profanity Sensor", str(entry), js_api=app, width=1216,
                                   height=800, min_size=(650, 560), background_color="#f6f7f2")
    app._window = window
    window.events.closed += app._close
    try:
        webview.start(gui="edgechromium")
    finally:
        app._close()
