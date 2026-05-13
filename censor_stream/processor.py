
from __future__ import annotations

import argparse
import logging
import queue
import re
import sys
import threading
import time
from typing import Optional

import numpy as np
import sounddevice as sd

from . import asr
from . import audio
from . import config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent (s, e) time spans."""
    if not spans:
        return []
    merged = []
    s, e = sorted(spans)[0]
    for ns, ne in sorted(spans)[1:]:
        if ns <= e:          # overlap or adjacent
            e = max(e, ne)
        else:
            merged.append((s, e))
            s, e = ns, ne
    merged.append((s, e))
    return merged


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CensorLoop:
    """
    Manages real-time audio capture, ASR processing, and censored playback.

    Architecture (threads):
      sounddevice callback  →  input_q  →  _drain_thread  →  _ring_buffer
                                                          →  _asr_q
      _asr_thread  ← _asr_q
      _asr_thread  → patches _playback_buffer (under _buf_lock)

      sounddevice output callback  ← _playback_buffer (under _buf_lock)
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._stop = threading.Event()

        # ── Derived sample counts ────────────────────────────────────────────
        self._hop_samples     = int(config.SAMPLE_RATE * args.chunk_ms / 1000.0)
        self._window_samples  = int(config.SAMPLE_RATE * args.window_ms / 1000.0)
        self._delay_samples   = int(config.SAMPLE_RATE * args.latency_ms / 1000.0)

        # ── Queues ───────────────────────────────────────────────────────────
        # input_q: raw chunks from the sounddevice callback
        self._input_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        # _asr_q: full windows ready for transcription
        self._asr_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)

        # ── Playback buffer (protected by lock) ──────────────────────────────
        # Stores float32 samples as a list; index 0 = oldest (next to play).
        # Using a plain list lets us do np.array(buf) cheaply for patching
        # and slice-assign for writes.
        buf_capacity = self._delay_samples + 20 * self._hop_samples
        self._playback_buffer: list[float] = []
        self._buf_capacity = buf_capacity
        self._buf_lock = threading.Lock()

        # ── ML models ────────────────────────────────────────────────────────
        print("Loading ASR model…", flush=True)
        self._asr_model = asr.load_model(args.model, args.device)
        self._vad = asr.load_vad()
        print("Models loaded.", flush=True)

        # ── Pre-compile profanity regex patterns ─────────────────────────────
        self._smart_regex: list[tuple[re.Pattern, str]] = [
            (re.compile(p, re.IGNORECASE), canon)
            for p, canon in config.SMART_PATTERNS
        ]

        # ── Ring buffer for ASR window assembly ──────────────────────────────
        self._ring = asr.ChunkRingBuffer(capacity_samples=self._window_samples)
        self._ring_lock = threading.Lock()

    # ── Audio callbacks ──────────────────────────────────────────────────────

    def _input_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """Called by sounddevice on the capture thread for each hop."""
        if status:
            log.warning("Input stream status: %s", status)
        mono = indata[:, 0].copy()
        try:
            self._input_q.put_nowait(mono)
        except queue.Full:
            log.warning("input_q full — dropping chunk (ASR can't keep up)")
        # Also push directly to playback buffer
        with self._buf_lock:
            self._playback_buffer.extend(mono.tolist())
            # Trim front if we've grown beyond capacity
            excess = len(self._playback_buffer) - self._buf_capacity
            if excess > 0:
                del self._playback_buffer[:excess]

    def _output_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        """Called by sounddevice on the playback thread for each output block."""
        if status:
            log.warning("Output stream status: %s", status)
        with self._buf_lock:
            available = len(self._playback_buffer)
            n = min(available, frames)
            if n > 0:
                outdata[:n, 0] = self._playback_buffer[:n]
                del self._playback_buffer[:n]
            if n < frames:
                outdata[n:, 0] = 0.0  # silence on underrun

    # ── Worker threads ───────────────────────────────────────────────────────

    def _drain_thread(self) -> None:
        """
        Drains input_q and feeds chunks into the ring buffer.
        When a full window is ready, posts it to _asr_q (non-blocking).
        Runs continuously so ASR latency never blocks audio capture.
        """
        last_post_time = 0.0

        while not self._stop.is_set():
            try:
                chunk = self._input_q.get(timeout=0.05)
            except queue.Empty:
                continue

            with self._ring_lock:
                self._ring.append(chunk)
                is_full = self._ring.is_full()
                if is_full:
                    window = self._ring.to_array()

            if not is_full:
                continue

            # Throttle: only post a new ASR window every chunk_ms
            now = time.monotonic()
            if (now - last_post_time) < (self.args.chunk_ms / 1000.0):
                continue
            last_post_time = now

            try:
                self._asr_q.put_nowait(window)
            except queue.Full:
                log.debug("asr_q full — ASR thread still busy, skipping window")

    def _asr_thread(self) -> None:
        """
        Pulls windows from _asr_q, runs VAD + transcription, and patches
        the playback buffer with beeps for detected profanity spans.
        """
        while not self._stop.is_set():
            try:
                window_audio = self._asr_q.get(timeout=0.1)
            except queue.Empty:
                continue

            # ── VAD check (skip silent windows) ─────────────────────────────
            if not asr.check_for_speech(self._vad, window_audio):
                log.debug("VAD: silent window, skipping ASR")
                continue

            # ── Transcription ────────────────────────────────────────────────
            try:
                segments = asr.transcribe_audio(self._asr_model, window_audio)
            except Exception:
                log.exception("ASR transcription error")
                continue

            # ── Detect profanity spans ───────────────────────────────────────
            raw_spans: list[tuple[float, float]] = []
            for seg in segments:
                for w in seg.words or []:
                    token = asr.normalise_token(w.word)
                    matched = False

                    if token in config.PROFANITY_LIST:
                        log.info("[CENSOR] list match: '%s' @ %.2f–%.2fs", token, w.start, w.end)
                        matched = True
                    else:
                        # Strip ALL non-alnum for regex (leetspeak matching)
                        token_stripped = re.sub(r"[^a-z0-9]", "", token)
                        for rgx, canon in self._smart_regex:
                            if rgx.fullmatch(token_stripped):
                                log.info(
                                    "[CENSOR] pattern match: '%s' → %s @ %.2f–%.2fs",
                                    w.word, canon, w.start, w.end,
                                )
                                matched = True
                                break

                    if matched:
                        pad = config.CENSOR_PAD_S
                        raw_spans.append((max(0.0, w.start - pad), w.end + pad))

            if not raw_spans:
                continue

            # Merge overlapping spans to avoid double-beeping
            spans = _merge_spans(raw_spans)

            # ── Patch playback buffer ────────────────────────────────────────
            with self._buf_lock:
                buf_len = len(self._playback_buffer)
                if buf_len == 0:
                    continue

                tail = np.array(self._playback_buffer, dtype=np.float32)
                tail_len = len(tail)
        
    # How many samples ago did this window START entering the buffer?
    # The window is window_samples long; the buffer head is the oldest
    # audio not yet played. We need to find where in the buffer the
    # window's t=0 maps to.
    #
    # The playback buffer holds `delay_samples` of unplayed audio.
    # The window we just transcribed ended ~now, meaning its END maps
    # to roughly `delay_samples` samples from the front of the buffer.
    # Its START maps to `delay_samples + window_samples` back.
    
                window_start_in_buf = tail_len - self._delay_samples - self._window_samples

                patched = False
                for s, e in spans:
                    s_idx = int(window_start_in_buf + s * config.SAMPLE_RATE)
                    e_idx = int(window_start_in_buf + e * config.SAMPLE_RATE)
        
                    # Clamp to valid buffer range
                    s_idx = max(0, s_idx)
                    e_idx = min(tail_len, e_idx)
        
                if e_idx > s_idx:
                    log.debug("Patching buffer[%d:%d] (buf_len=%d)", s_idx, e_idx, tail_len)
                    audio.replace_with_beep(tail, s_idx, e_idx)
                    patched = True

            if patched:
                self._playback_buffer[:] = tail.tolist()

        # ── VAD check (skip silent windows) ─────────────────────────────
            if not self.args.no_vad and not asr.check_for_speech(self._vad, window_audio):
                log.debug("VAD: silent window, skipping ASR")
                continue       
    
    # ── Public entry point ───────────────────────────────────────────────────

    def run(self) -> None:
        """Start all streams and worker threads; block until Ctrl-C."""
        blocksize = 512  # output callback block size (≈32 ms @ 16 kHz)

        out_stream = sd.OutputStream(
            samplerate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            dtype="float32",
            device=self.args.output_id,
            blocksize=blocksize,
            callback=self._output_callback,
        )
        in_stream = sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=config.CHANNELS,
            dtype="float32",
            device=self.args.input_id,
            blocksize=self._hop_samples,
            callback=self._input_callback,
        )

        drain_t = threading.Thread(target=self._drain_thread, name="drain", daemon=True)
        asr_t   = threading.Thread(target=self._asr_thread,  name="asr",   daemon=True)

        out_stream.start()
        in_stream.start()
        drain_t.start()
        asr_t.start()

        print(
            f"Running — latency {self.args.latency_ms} ms, "
            f"window {self.args.window_ms} ms, "
            f"hop {self.args.chunk_ms} ms.  "
            "Press Ctrl-C to stop.",
            flush=True,
        )

        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping…", flush=True)
        finally:
            self._stop.set()
            drain_t.join(timeout=1.0)
            asr_t.join(timeout=2.0)
            in_stream.stop();  in_stream.close()
            out_stream.stop(); out_stream.close()
            print("Stopped.", flush=True)