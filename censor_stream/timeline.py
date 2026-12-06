from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass
class AnalysisWindow:
    epoch: int
    start: int
    commit_start: int
    commit_end: int
    samples: np.ndarray


class DelayedAudio:
    """Use absolute capture frame numbers for analysis and delayed playback."""

    def __init__(self, channels: int, delay: int, window: int, hop: int, lookahead: int) -> None:
        self.delay = delay
        self.window = window
        self.hop = hop
        self.lookahead = lookahead
        self.capacity = max(delay, window) + 4 * hop
        self._original = np.empty((self.capacity, channels), dtype=np.float32)
        self._playback = np.empty_like(self._original)
        self._checked = np.zeros(self.capacity, dtype=np.bool_)
        self._lock = threading.Lock()
        self._epoch = 0
        self._first = 0
        self._written = 0
        self._read: int | None = None
        self._provisional: tuple[tuple[int, int], ...] = ()
        self._last_requested = 0
        self._last_checked = 0
        self.muted_frames = 0
        self.missing_frames = 0
        self.skipped_hops = 0

    def _regions(self, start: int, length: int):
        first = start % self.capacity
        size = min(length, self.capacity - first)
        if size:
            yield slice(first, first + size), slice(0, size)
        if size < length:
            yield slice(0, length - size), slice(size, length)

    def capture(self, samples: np.ndarray, *, discontinuity: bool = False) -> int:
        """Return the absolute index of the first frame in the capture block."""
        with self._lock:
            start = self._written
            if discontinuity:
                self._epoch += 1
                self._first = start
                self._read = None
                self._provisional = ()
                self._last_requested = start
                self._last_checked = start
            self._written += len(samples)
            retained = samples[-self.capacity:]
            for ring, data in self._regions(self._written - len(retained), len(retained)):
                self._original[ring] = retained[data]
                self._playback[ring] = retained[data]
                self._checked[ring] = False
            return start

    def newest_window(self, *, incremental: bool = False) -> AnalysisWindow | None:
        with self._lock:
            captured = self._written - self._first
            end = self._first + ((captured - self.lookahead) // self.hop) * self.hop
            if end <= self._last_requested:
                return None

            self.skipped_hops += (end - self._last_requested) // self.hop - 1
            previous = self._last_requested
            self._last_requested = end
            window_end = end + self.lookahead
            start = window_end - self.window
            if incremental:
                start = max(previous, start)
            first = max(start, self._first, self._written - self.capacity)
            samples = np.zeros((window_end - start, self._original.shape[1]), dtype=np.float32)
            for ring, data in self._regions(first, window_end - first):
                samples[first - start + data.start:first - start + data.stop] = self._original[ring]
            # An overlapping window can cover earlier missed hops that still have context.
            left_context = min(self.hop, self.window - self.lookahead - self.hop)
            commit_start = start if incremental else max(self._last_checked, start + left_context, self._first)
            return AnalysisWindow(self._epoch, start, commit_start, end, samples)

    def complete(self, window: AnalysisWindow, mute_spans: list[tuple[int, int]],
                 provisional=()) -> None:
        """Silence unread playback in absolute, end-exclusive frame ranges."""
        with self._lock:
            if window.epoch != self._epoch:
                return
            self._provisional = tuple(provisional)
            self._last_checked = max(self._last_checked, window.commit_end)
            unread = self._first if self._read is None else self._read
            first = max(self._first, self._written - self.capacity, unread)
            for start, stop in mute_spans:
                begin = max(first, start)
                end = min(stop, self._written)
                if begin < end:
                    for ring, _ in self._regions(begin, end - begin):
                        self._playback[ring] = 0

            begin = max(first, window.commit_start)
            if begin < window.commit_end:
                for ring, _ in self._regions(begin, window.commit_end - begin):
                    self._checked[ring] = True

    def render(self, output: np.ndarray, *, mute_unchecked: bool) -> int | None:
        output.fill(0)
        with self._lock:
            if self._read is None:
                if self._written - self._first < self.delay + len(output):
                    return None
                self._read = self._first

            start = self._read
            self._read += len(output)
            begin = max(start, self._written - self.capacity)
            end = min(self._read, self._written)
            self.missing_frames += len(output) - max(0, end - begin)
            if begin < end:
                for ring, data in self._regions(begin, end - begin):
                    target = output[begin - start + data.start:begin - start + data.stop]
                    samples = self._playback[ring]
                    if target.shape[1] == 1 and samples.shape[1] == 2:
                        samples = samples.mean(axis=1, keepdims=True)
                    if mute_unchecked:
                        checked = self._checked[ring]
                        np.copyto(target, samples, where=checked[:, None])
                        self.muted_frames += len(checked) - np.count_nonzero(checked)
                    else:
                        target[:] = samples
                for a, b in self._provisional:
                    low, high = max(begin, a), min(end, b)
                    if low < high:
                        output[low - start:high - start] = 0
            return start
