from __future__ import annotations

import numpy as np
import webrtcvad
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
_FRAME_SAMPLES = 480
_FRAME_BYTES = _FRAME_SAMPLES * 2
_PUNCTUATION = str.maketrans("", "", ".,!?;:\"'")


class ShortWindowWhisper(WhisperModel):
    """Keep live windows short when faster-whisper pads features for the encoder."""

    def __init__(self, *args, window_ms: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Whisper frames are 10 ms. Keep the full input and two seconds of padding.
        self._encoder_frames = ((window_ms + 19) // 20) * 2 + 200

    def encode(self, features):
        # CTranslate2 accepts a shorter frame axis and keeps timestamp units unchanged.
        return super().encode(features[..., :self._encoder_frames])


def load_model(
    model_name: str, device: str, *, cpu_threads: int = 0, window_ms: int | None = None
) -> WhisperModel:
    compute_type = "int8" if device == "cpu" else "float16"
    options = dict(device=device, compute_type=compute_type, cpu_threads=cpu_threads)
    if window_ms is not None:
        return ShortWindowWhisper(model_name, window_ms=window_ms, **options)
    return WhisperModel(model_name, **options)


def load_vad() -> webrtcvad.Vad:
    return webrtcvad.Vad(2)


def check_for_speech(
    vad: webrtcvad.Vad, audio: np.ndarray, *, pcm_bytes: bytes | None = None
) -> bool:
    """Check the complete 30 ms, 16 kHz mono frames in the window."""
    raw = pcm_bytes
    if raw is None:
        raw = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16).tobytes()
    return any(
        vad.is_speech(raw[i:i + _FRAME_BYTES], SAMPLE_RATE)
        for i in range(0, len(raw) - _FRAME_BYTES + 1, _FRAME_BYTES)
    )


def normalise_token(raw_word: str) -> str:
    return raw_word.strip().lower().translate(_PUNCTUATION)


def transcribe_audio(model: WhisperModel, audio: np.ndarray, *, fast: bool = False) -> list:
    """Return recognized segments with word timestamps relative to the window."""
    options = {}
    if fast:
        options.update(language="en", beam_size=1, temperature=0.0,
                       condition_on_previous_text=False)
    segments, _ = model.transcribe(
        audio, vad_filter=False, word_timestamps=True, **options
    )
    return list(segments)
