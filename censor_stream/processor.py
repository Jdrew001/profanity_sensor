from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from collections import deque
from contextlib import ExitStack
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from . import audio, config
from .timeline import AnalysisWindow, DelayedAudio
from .utils import AudioRoute

log = logging.getLogger(__name__)


class CensorLoop:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.fast = args.profile in ("windows-fast", "windows-live")
        self.streaming = args.profile == "windows-live"
        if self.fast:
            self.route = AudioRoute.windows(args.source, args.input_id, args.output_id)
        else:
            self.route = AudioRoute(args.input_id, args.output_id, config.SAMPLE_RATE,
                                    config.CHANNELS, config.CHANNELS)
        self.rate = self.route.rate
        self.pad_s = config.CENSOR_PAD_S if args.pad_ms is None else args.pad_ms / 1000
        self.window_samples = self.rate * args.window_ms // 1000
        self.timeline = DelayedAudio(
            self.route.input_channels,
            delay=self.rate * args.latency_ms // 1000,
            window=self.window_samples,
            hop=self.rate * args.chunk_ms // 1000,
            lookahead=self.rate * args.lookahead_ms // 1000,
        )

        self._stop = threading.Event()
        self._wake = threading.Event()
        self._on_level = None
        self._stream_flags = 0
        self._asr_errors = 0
        self._delay_ms: deque[float] = deque(maxlen=8192)
        self._analysis_ms: deque[float] = deque(maxlen=8192)
        print(self.route.describe(), flush=True)
        if self.streaming:
            from .spotter import StreamingSpotter

            self._spotter = StreamingSpotter(
                self.rate, config.PROFANITY_LIST, self.pad_s * 1000, args.dry_run,
            )
            return
        from . import asr

        factor = gcd(asr.SAMPLE_RATE, self.rate)
        self._asr_ratio = (asr.SAMPLE_RATE // factor, self.rate // factor)
        print(f"Loading {args.model} on {args.device}...", flush=True)
        self._model = asr.load_model(
            args.model, args.device, cpu_threads=4 if self.fast else 0,
            window_ms=args.window_ms if self.fast else None,
        )
        self._vad = None if args.no_vad else asr.load_vad()
        if self.fast:
            warmup = np.zeros(asr.SAMPLE_RATE * args.window_ms // 1000, dtype=np.float32)
            asr.transcribe_audio(self._model, warmup, fast=True)

    def _capture(self, samples: np.ndarray, status) -> int:
        start = self.timeline.capture(
            samples, discontinuity=status.input_overflow or status.input_underflow
        )
        self._wake.set()
        return start

    def _input_callback(self, samples, frames, time_info, status) -> None:
        self._stream_flags += bool(status)
        self._capture(samples, status)

    def _output_callback(self, output, frames, time_info, status) -> None:
        self._stream_flags += bool(status)
        self.timeline.render(output, mute_unchecked=False)

    def _duplex_callback(self, samples, output, frames, time_info, status) -> None:
        self._stream_flags += bool(status)
        captured = self._capture(samples, status)
        played = self.timeline.render(output, mute_unchecked=not self.args.dry_run)
        if played is not None and time_info.inputBufferAdcTime and time_info.outputBufferDacTime:
            device_delay = time_info.outputBufferDacTime - time_info.inputBufferAdcTime
            self._delay_ms.append((device_delay + (captured - played) / self.rate) * 1000)

    def _mute_spans(self, window: AnalysisWindow) -> list[tuple[int, int]]:
        from . import asr

        mono = window.samples.mean(axis=1)
        analysis_audio = resample_poly(mono, *self._asr_ratio)
        if self._vad is not None and not asr.check_for_speech(self._vad, analysis_audio):
            return []

        started = time.perf_counter()
        segments = asr.transcribe_audio(self._model, analysis_audio, fast=self.fast)
        self._analysis_ms.append((time.perf_counter() - started) * 1000)

        spans = []
        for segment in segments:
            for word in segment.words or []:
                if not audio.matches_word(word.word):
                    continue
                start = max(0, math.floor((word.start - self.pad_s) * self.rate))
                end = min(len(mono), math.ceil((word.end + self.pad_s) * self.rate))
                if start >= end:
                    continue
                if self.args.dry_run:
                    print(f"[CENSOR] {asr.normalise_token(word.word)} at {(window.start + start) / self.rate:.2f}s", flush=True)
                else:
                    spans.append((window.start + start, window.start + end))

        return audio.merge_spans(spans)

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.1)
            self._wake.clear()
            window = self.timeline.newest_window(incremental=self.streaming)
            if window is None:
                continue
            try:
                if self.streaming:
                    started = time.perf_counter()
                    spans = self._spotter.mute_spans(window)
                    self._analysis_ms.append((time.perf_counter() - started) * 1000)
                else:
                    spans = self._mute_spans(window)
            except Exception:
                self._asr_errors += 1
                if self._asr_errors == 1:
                    log.exception("Speech recognition failed")
                continue
            provisional = self._spotter.provisional if self.streaming else ()
            self.timeline.complete(window, spans, provisional)
            if self._on_level is not None and self.streaming:
                self._on_level(window.commit_end / self.rate, self._spotter.energy[-1])

    def _open_streams(self, stack: ExitStack) -> list:
        options = dict(samplerate=self.rate, dtype="float32")
        if self.fast:
            wasapi = sd.WasapiSettings(auto_convert=True)
            stream = sd.Stream(
                **options, device=(self.route.input_id, self.route.output_id),
                channels=(self.route.input_channels, self.route.output_channels),
                extra_settings=(wasapi, wasapi), latency="low", callback=self._duplex_callback,
            )
            return [stack.enter_context(stream)]

        source = stack.enter_context(sd.InputStream(
            **options, channels=self.route.input_channels, device=self.route.input_id,
            callback=self._input_callback,
        ))
        playback = stack.enter_context(sd.OutputStream(
            **options, channels=self.route.output_channels, device=self.route.output_id,
            callback=self._output_callback,
        ))
        return [source, playback]

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def run(self, duration_s: float | None = None, *, on_ready=None, on_level=None) -> None:
        self._on_level = on_level
        worker = threading.Thread(target=self._worker, name="speech-recognition", daemon=True)
        try:
            with ExitStack() as stack:
                streams = self._open_streams(stack)
                worker.start()
                if self.route.cable_id is not None:
                    from .windows_audio import route_default_playback

                    cable_name = sd.query_devices(self.route.cable_id, kind="output")["name"]
                    stack.enter_context(route_default_playback(cable_name))
                print(
                    f"Running with {self.args.latency_ms} ms buffering. Press Ctrl+C to stop.",
                    flush=True,
                )
                started = time.monotonic()
                if on_ready is not None:
                    on_ready()
                while not self._stop.is_set() and (duration_s is None or time.monotonic() - started < duration_s):
                    if not all(stream.active for stream in streams):
                        raise RuntimeError("An audio device stopped. Check the connection and start again.")
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop.set()
            self._wake.set()
            if worker.ident is not None:
                worker.join(2)
            self._report()

    def _report(self) -> None:
        print(
            f"Stream status events: {self._stream_flags}. "
            f"Missing output audio: {1000 * self.timeline.missing_frames / self.rate:.0f} ms. "
            f"Muted unchecked audio: {1000 * self.timeline.muted_frames / self.rate:.0f} ms. "
            f"Skipped ASR windows: {self.timeline.skipped_hops}. "
            f"ASR errors: {self._asr_errors}.",
            flush=True,
        )
        if self._delay_ms:
            print(f"Capture-to-playback delay p95: {np.percentile(self._delay_ms, 95):.0f} ms.")
        if self._analysis_ms:
            print(f"Analysis p95: {np.percentile(self._analysis_ms, 95):.2f} ms.")
        if self.streaming:
            print(f"Keyword detections: {self._spotter.detections}.")
