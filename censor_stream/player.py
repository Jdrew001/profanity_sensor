"""Play local media through a loopback-only, look-ahead audio filter."""
from __future__ import annotations

from contextlib import ExitStack
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
import subprocess
import threading
import webbrowser

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from scipy.signal import resample_poly

from . import asr
from .media import CLOCK, FFMPEG_FLAGS, RATE, word_spans

PLAY_RATE = 48000
BLOCK = PLAY_RATE * 5
CONTEXT = PLAY_RATE * 2
FRAME_BYTES = 4  # two little-endian int16 channels


def write_filtered(source, dest, model, pad_ms):
    """Analyze a bounded window before releasing its center to the player."""
    previous = b""
    position = 0
    carry = []
    upcoming = source.read(FRAME_BYTES * (BLOCK + CONTEXT))
    while upcoming:
        frames = min(BLOCK, len(upcoming) // FRAME_BYTES)
        size = frames * FRAME_BYTES
        stereo = np.frombuffer(previous + upcoming, dtype="<i2").reshape(-1, 2)
        mono = stereo.mean(axis=1, dtype=np.float32) / 32768
        analysis = resample_poly(mono, 1, 3)
        start = len(previous) // FRAME_BYTES
        output = stereo[start:start + frames].copy()
        origin = position - start
        spans = carry + [(origin + a * 3, origin + b * 3)
                         for a, b in word_spans(model, analysis, round(RATE * pad_ms / 1000))]
        for a, b in spans:
            low, high = max(0, a - position), min(frames, b - position)
            if low < high:
                output[low:high] = 0
        position += frames
        carry = [(a, b) for a, b in spans if b > position]
        dest.write(output.tobytes())
        previous = upcoming[:size][-CONTEXT * FRAME_BYTES:]
        upcoming = upcoming[size:] + source.read(BLOCK * FRAME_BYTES)


def stream_media(path, model, pad_ms, destination):
    ffmpeg = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path)]
    decode = ffmpeg + ["-map", "0:a:0", "-af", CLOCK, "-ar", "48000", "-ac", "2",
                       "-f", "s16le", "pipe:1"]
    # Only the filtered pipe is mapped to the audio stream of the player.
    encode = ffmpeg + ["-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "pipe:0",
                       "-map", "0:V:0?", "-map", "1:a:0", "-sn", "-dn",
                       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", "-b:a", "192k",
                       "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                       "-frag_duration", "500000", "-f", "mp4", "pipe:1"]
    failures = []
    with ExitStack() as stack:
        decoder = stack.enter_context(subprocess.Popen(decode, stdout=subprocess.PIPE, creationflags=FFMPEG_FLAGS))
        encoder = stack.enter_context(subprocess.Popen(encode, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                       creationflags=FFMPEG_FLAGS))
        def feed():
            try:
                with encoder.stdin:
                    write_filtered(decoder.stdout, encoder.stdin, model, pad_ms)
            except Exception as exc:
                failures.append(exc)
                encoder.terminate()
            finally:
                decoder.stdout.close()
        feeder = threading.Thread(target=feed, name="media-lookahead", daemon=True)
        feeder.start()
        try:
            while block := encoder.stdout.read1(65536):
                destination.write(block)
            feeder.join()
            if failures:
                raise RuntimeError(f"Could not prepare playback: {failures[0]}")
            if encoder.wait() or decoder.wait():
                raise RuntimeError("FFmpeg could not stream this media.")
        finally:
            for process in (encoder, decoder):
                if process.poll() is None:
                    process.terminate()
            feeder.join()


def media_server(path: Path, model_name, device, pad_ms):
    from .media import has_video

    path = path.resolve(strict=True)
    element = "video" if has_video(path) else "audio"
    model = None
    playback_lock = threading.Lock()
    token = "/" + secrets.token_urlsafe(24)
    name = html.escape(path.name)
    ui = Path(__file__).with_name("ui")
    poster = None
    poster_attr = f'poster="{token}/poster.jpg"' if element == "video" else ""
    template = (ui / "player.html").read_text(encoding="utf-8")
    page = (template.replace("{poster}", poster_attr).replace("{token}", token)
            .replace("{element}", element).replace("{name}", name).encode())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal model, poster
            if self.path == token:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path in (token + "/style.css", token + "/dm-sans.woff2", token + "/icons.svg"):
                filename = self.path.rsplit("/", 1)[1]
                mime = {"style.css": "text/css", "dm-sans.woff2": "font/woff2", "icons.svg": "image/svg+xml"}
                body = (ui / filename).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime[filename])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == token + "/poster.jpg" and element == "video":
                if poster is None:
                    command = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
                               "-map", "0:V:0", "-frames:v", "1", "-vf", "scale='min(960,iw)':-2",
                               "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
                    try:
                        poster = subprocess.check_output(command, stderr=subprocess.DEVNULL,
                                                         timeout=8, creationflags=FFMPEG_FLAGS)
                    except (subprocess.SubprocessError, OSError):
                        poster = b""
                if not poster:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(poster)))
                self.end_headers()
                self.wfile.write(poster)
            elif self.path == token + "/play.mp4":
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    with playback_lock:
                        if model is None:
                            model = asr.load_model(model_name, device)
                        stream_media(path, model, pad_ms, self.wfile)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # The player closed or reloaded the tab.
                except RuntimeError as exc:
                    print(exc, flush=True)
            else:
                self.send_error(404)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    return server, f"http://127.0.0.1:{server.server_port}{token}", element


def play(path: Path, model_name, device, pad_ms):
    server, url, _ = media_server(path, model_name, device, pad_ms)
    with server:
        print(f"Press Play in the browser. Ctrl+C closes the player.\n{url}", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
