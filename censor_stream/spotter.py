"""Incremental English keyword detection on the playback clock."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from pocketsphinx import Decoder

from .audio import merge_spans
from .timeline import AnalysisWindow

# Confirming pronunciations in ARPABET and the estimated number of phones
# that can follow a match (including common inflections).
_KEYWORDS = {
    "fuck": (("F AH K", "F AA K"), 3),
    "shit": (("SH IH T",), 2),
    "asshole": (("AE S HH OW L",), 3),
    "bastard": (("B AE S T ER D",), 2),
    "bitch": (("B IH CH",), 2),
    "dick": (("D IH K", "D IH G"), 0),
    "cunt": (("K AH N T", "K AH N"), 0),
    "motherfucker": (("M AH DH ER F AH K",), 4),
    "slut": (("S L AH T",), 0),
    "whore": (("HH AO R",), 0),
}

# The prefix search can be withdrawn while frames are still in the delay buffer.
# A later, independently scored pronunciation confirms the word or vetoes it.
_PREFIXES = {
    "fuck": ("F AH",), "shit": ("SH IH",), "asshole": ("AE S",),
    "bastard": ("B AE S",), "bitch": ("B IH",), "dick": ("D IH",),
    "cunt": ("K AH",), "motherfucker": ("M AH DH ER F",),
    "slut": ("S L AH",), "whore": ("HH AO",),
}

# Competing pronunciations give short, easily confused words an acoustic veto.
_COMPETITORS = {
    "shit": ("SH IH P", "SH IY T"),
    "fuck": ("F AH N", "F IH K", "F OW K"),
    "dick": ("T IH K", "D AH K", "K IH CH", "D EY"),
    "bitch": ("B IY CH", "P IH CH"),
    "cunt": ("K AE N", "K AH M", "K AW N T"),
    "motherfucker": ("M AH DH ER", "M AH DH ER Z"),
    "asshole": ("AE S P", "AE SH L"),
    "bastard": ("B AE S G", "B AE S K"),
    "whore": ("HH AO R S", "F AO R"),
    "slut": ("S L AH G", "S L AH SH"),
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
        self.prefixes = {}
        self.calibration = json.loads(Path(__file__).with_name("calibration.json").read_text())
        entries = []
        for word, (variants, tail) in _KEYWORDS.items():
            if word not in words:
                continue
            for i, phones in enumerate(_PREFIXES[word]):
                label = f"prefix_{word}_{i}"
                self.prefixes[label] = word
                entries.append((label, phones))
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
        self.pending = {}
        self.provisional = []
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

    def _detected_spans(self, now):
        self.pending = {w: p for w, p in self.pending.items() if now < p[1]}
        if max(self.energy) < 0.008 or not self.decoder.hyp():
            return
        recent = [s for s in self.decoder.seg() or ()
                  if self.pcm_origin + (s.end_frame + 1) * 160 >= self.pcm_count - 2400]
        rivals = [(self.competitors[s.word.strip()], s) for s in recent
                  if s.word.strip() in self.competitors]

        def at(frame):
            return self.first_frame + (self.pcm_origin + frame * 160) * self.rate // 16000

        for word, rival in rivals:
            pending = self.pending.get(word)
            if (pending and abs(at(rival.start_frame) - pending[0]) <= self.rate * 0.08
                    and rival.prob >= pending[2] - 0.003):
                del self.pending[word]

        for segment in recent:
            label = segment.word.strip()
            key = (label, segment.start_frame)
            if key in self.seen or (label not in self.labels and label not in self.prefixes):
                continue
            prefix = label in self.prefixes
            word = self.prefixes[label] if prefix else self.labels[label][0]
            threshold = self.calibration.get(word, {}).get("prefix" if prefix else "full", 0.0)
            if segment.prob < threshold:
                continue
            self.seen.add(key)
            if any(other == word and abs(s.start_frame - segment.start_frame) <= 8
                   and s.end_frame >= segment.end_frame - 3
                   and s.prob >= segment.prob - 0.003 for other, s in rivals):
                continue
            onset, offset = at(segment.start_frame), at(segment.end_frame + 1)
            if onset < self.last_word_end.get(word, -1):
                continue
            if prefix:
                # A short lease bounds silence on an unconfirmed soundalike.
                deadline = min(offset + self.rate // 5, now + self.rate // 8)
                if deadline > now:
                    self.pending[word] = (onset, deadline, segment.prob)
                continue
            self.pending.pop(word, None)
            self.last_word_end[word] = offset
            self.detections += 1
            if self.dry_run:
                print(f"[CENSOR] {word} at {onset / self.rate:.2f}s", flush=True)
                continue
            _, phones, remaining = self.labels[label]
            tail = min(self.rate * 0.32, remaining * (offset - onset) / phones)
            yield max(self.first_frame, onset - self.pad), offset + round(tail) + self.pad

    def mute_spans(self, window: AnalysisWindow) -> list[tuple[int, int]]:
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
        spans.extend(self._detected_spans(end))
        self.provisional = [] if self.dry_run else [
            (max(self.first_frame, onset - self.pad), min(end, deadline))
            for onset, deadline, _ in self.pending.values()
        ]

        # Keep the predicted word tail active as new audio arrives.
        merged = merge_spans(spans)
        self.active = [(a, b) for a, b in merged if b > end]
        self.next_frame = end
        return [(a, min(b, end)) for a, b in merged if a < end]
