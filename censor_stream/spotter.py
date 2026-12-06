"""Incremental English keyword detection on the playback clock."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from pocketsphinx import Decoder

from .audio import merge_spans
from .timeline import AnalysisWindow

# Phone sequences are ARPABET. Long words can trigger once a distinctive prefix
# arrives. The last column estimates how many phones may follow the trigger.
_KEYWORDS = {
    "fuck": (("F AH K", "F AA K"), 3),
    "shit": (("SH IH T",), 2),
    "asshole": (("AE S HH",), 3),
    "bastard": (("B AE S T",), 2),
    "bitch": (("B IH CH",), 2),
    "dick": (("D IH K",), 0),
    "cunt": (("K AH N T",), 0),
    "motherfucker": (("M AH DH ER F",), 4),
    "slut": (("S L AH T",), 0),
    "whore": (("HH AO R",), 0),
}

# Competing pronunciations give short, easily confused words an acoustic veto.
_COMPETITORS = {
    "shit": ("SH IH P", "SH IY T"),
    "fuck": ("F AH N", "F IH K", "F OW K"),
    "dick": ("T IH K", "D AH K", "K IH CH", "D EY"),
    "bitch": ("B IY CH", "P IH CH"),
}


class StreamingSpotter:
    """Feed contiguous PCM to the acoustic model and patch only unplayed samples."""

    def __init__(self, rate: int, words, pad_ms: float, dry_run: bool = False):
        self.rate = rate
        self.pad = round(rate * pad_ms / 1000)
        self.dry_run = dry_run
        self.decoder = Decoder(lm=None, kws_delay=0, loglevel="ERROR")
        self.labels = {}
        self.competitors = {}
        entries = []
        for word, (variants, tail) in _KEYWORDS.items():
            if word not in words:
                continue
            for i, phones in enumerate(variants):
                label = f"target_{word}_{i}"
                self.labels[label] = (word, len(phones.split()), tail)
                entries.append((label, phones))
            for i, phones in enumerate(_COMPETITORS.get(word, ())):
                label = f"clean_{word}_{i}"
                self.competitors[label] = word
                entries.append((label, phones))
        if not entries:
            raise ValueError("The English keyword profile needs an enabled keyword in config.toml.")
        for i, (label, phones) in enumerate(entries):
            self.decoder.add_word(label, phones, i == len(entries) - 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "keywords.txt"
            path.write_text("".join(f"{label} /1e-2/\n" for label, _ in entries), encoding="ascii")
            self.decoder.add_kws("live", str(path))
        self.decoder.activate_search("live")
        self.epoch = None
        self.next_frame = None
        self.running = False
        self.detections = 0

    def _restart_search(self, pcm_origin: int):
        if self.running:
            self.decoder.end_utt()
        self.decoder.start_utt()
        self.running = True
        self.pcm_origin = pcm_origin
        self.seen = set()

    def _reset(self, window: AnalysisWindow):
        self._restart_search(0)
        self.resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        self.first_frame = window.start
        self.epoch = window.epoch
        self.pcm_count = 0
        self.history = bytearray()
        self.active = []
        self.last_word_end = {}
        self.energy = deque(maxlen=8)

    def _consume(self, pcm: bytes):
        # Bound native search history during long sessions. Replay enough left
        # context for words crossing the reset, without re-emitting old matches.
        if self.pcm_count - self.pcm_origin >= 30 * 16000:
            self._restart_search(self.pcm_count - len(self.history) // 2)
            self.decoder.process_raw(bytes(self.history), False, False)
            self.seen.update((s.word.strip(), s.start_frame) for s in self.decoder.seg() or ())
        self.decoder.process_raw(pcm, False, False)
        self.pcm_count += len(pcm) // 2
        self.history.extend(pcm)
        del self.history[:-32000]  # one second of 16 kHz int16 PCM

    def _detected_spans(self):
        if max(self.energy) < 0.008 or not self.decoder.hyp():
            return
        recent = [s for s in self.decoder.seg() or ()
                  if self.pcm_origin + (s.end_frame + 1) * 160 >= self.pcm_count - 2400]
        rivals = [(self.competitors[s.word.strip()], s) for s in recent
                  if s.word.strip() in self.competitors]
        for segment in recent:
            label = segment.word.strip()
            key = (label, segment.start_frame)
            if key in self.seen or label not in self.labels:
                continue
            self.seen.add(key)
            word, phones, remaining = self.labels[label]
            if any(other == word and abs(s.start_frame - segment.start_frame) <= 5
                   and s.prob >= segment.prob - 0.003 for other, s in rivals):
                continue
            start_pcm = self.pcm_origin + segment.start_frame * 160
            end_pcm = self.pcm_origin + (segment.end_frame + 1) * 160
            onset = self.first_frame + start_pcm * self.rate // 16000
            offset = self.first_frame + end_pcm * self.rate // 16000
            if onset < self.last_word_end.get(word, -1):
                continue
            self.last_word_end[word] = offset
            self.detections += 1
            if self.dry_run:
                print(f"[CENSOR] {word} at {onset / self.rate:.2f}s", flush=True)
                continue
            phone_length = (offset - onset) / phones
            tail = min(self.rate * 0.32, remaining * phone_length)
            yield max(self.first_frame, onset - self.pad), offset + round(tail) + self.pad

    def patches(self, window: AnalysisWindow) -> list[tuple[int, np.ndarray]]:
        if window.epoch != self.epoch or window.start != self.next_frame:
            self._reset(window)
        mono = window.samples.mean(axis=1)
        self.energy.append(float(np.max(np.abs(mono))))
        block = av.AudioFrame.from_ndarray(mono[None, :], format="flt", layout="mono")
        block.sample_rate = self.rate
        for frame in self.resampler.resample(block):
            self._consume(frame.to_ndarray().tobytes())

        first = window.start
        end = window.commit_end
        spans = [(max(first, a), b) for a, b in self.active if b > first]
        spans.extend(self._detected_spans())

        # Merge overlaps before generating the tone so later chunks preserve phase.
        merged = merge_spans(spans)
        self.active = [(a, b) for a, b in merged if b > end]
        self.next_frame = end
        patches = []
        for a, b in merged:
            stop = min(b, end)
            if stop > a:
                frames = np.arange(a, stop)
                fade = np.minimum(1.0, (b - frames) / max(1, 0.003 * self.rate))
                tone = 0.12 * fade * np.sin(2 * np.pi * 1000 * (frames % self.rate) / self.rate)
                patches.append((a, tone.astype(np.float32)))
        return patches
