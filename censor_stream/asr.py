
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
import webrtcvad
from faster_whisper import WhisperModel

from . import config


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str, device: str) -> WhisperModel:
    """Load and return a faster-whisper model."""
    compute_type = "int8" if device == "cpu" else "float16"
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def load_vad() -> webrtcvad.Vad:
    """Return a WebRTC VAD at aggressiveness level 2."""
    return webrtcvad.Vad(2)


# ---------------------------------------------------------------------------
# Chunk-based ring buffer
# ---------------------------------------------------------------------------

class ChunkRingBuffer:
    """
    A fixed-capacity audio ring buffer that stores chunks (np.ndarray)
    rather than individual samples.

    This avoids the O(n) Python-object cost of deque.extend([float, ...])
    seen in the original code.  Instead, extend() is O(1) (one deque append
    + optional popleft of old chunks).

    Usage:
        buf = ChunkRingBuffer(capacity_samples=32000)
        buf.append(chunk)                  # O(1)
        window = buf.to_array()            # O(window / chunk_size) np.concat
        full   = buf.is_full()
    """

    def __init__(self, capacity_samples: int) -> None:
        self.capacity = capacity_samples
        self._chunks: deque[np.ndarray] = deque()
        self._total: int = 0

    def append(self, chunk: np.ndarray) -> None:
        self._chunks.append(chunk)
        self._total += len(chunk)
        # Evict oldest chunks until we're within capacity
        while self._total > self.capacity:
            evicted = self._chunks.popleft()
            self._total -= len(evicted)

    def is_full(self) -> bool:
        return self._total >= self.capacity

    def total_samples(self) -> int:
        return self._total

    def to_array(self) -> np.ndarray:
        """Return the buffered audio as a single contiguous float32 array."""
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        arr = np.concatenate(self._chunks)
        # Trim to exactly capacity (the head may be slightly over)
        return arr[-self.capacity:] if len(arr) > self.capacity else arr


# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------

# VAD works on 30 ms frames of 16-bit PCM
_FRAME_MS = 30
_FRAME_SAMPLES = int(_FRAME_MS / 1000 * config.SAMPLE_RATE)  # 480 @ 16 kHz
_FRAME_BYTES = _FRAME_SAMPLES * 2                              # 2 bytes / sample


def _to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Convert a float32 audio array to raw 16-bit PCM bytes."""
    return np.clip(audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()


def check_for_speech(
    vad: webrtcvad.Vad,
    audio: np.ndarray,
    *,
    pcm_bytes: Optional[bytes] = None,
) -> bool:
    """
    Return True if any 30 ms frame in *audio* is detected as speech.

    Pass pre-computed *pcm_bytes* to skip the float→int16 conversion when
    the caller already has it (e.g. from a previous call).
    """
    raw = pcm_bytes if pcm_bytes is not None else _to_pcm16_bytes(audio)
    for i in range(0, len(raw) - _FRAME_BYTES, _FRAME_BYTES):
        frame = raw[i : i + _FRAME_BYTES]
        if vad.is_speech(frame, config.SAMPLE_RATE):
            return True
    return False


# ---------------------------------------------------------------------------
# Token normalisation
# ---------------------------------------------------------------------------

# Characters to strip from the *end* of a word token (punctuation Whisper
# appends).  We do NOT strip internal characters so that smart_patterns can
# still match leetspeak like "f*ck".
_TRAILING_PUNCT = str.maketrans("", "", ".,!?;:\"'")


def normalise_token(raw_word: str) -> str:
    """
    Normalise a Whisper word token for profanity list lookup.

    Steps:
      1. Strip surrounding whitespace.
      2. Lowercase.
      3. Remove trailing punctuation only (preserve internal special chars).
    """
    return raw_word.strip().lower().translate(_TRAILING_PUNCT)


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_audio(model: WhisperModel, audio: np.ndarray) -> list:
    """
    Transcribe *audio* and return a list of Segment objects with word
    timestamps.  Returns an empty list on error (caller should log).

    Notes:
    - language=None  → auto-detect per window (cheap for short clips).
    - vad_filter=False because we run our own VAD upstream to avoid paying
      the Whisper VAD cost on silent windows.
    - word_timestamps=True is required for span-level censoring.
    """
    segments, _info = model.transcribe(
        audio,
        language=None,
        vad_filter=False,
        word_timestamps=True,
    )
    return list(segments)  # consume the generator