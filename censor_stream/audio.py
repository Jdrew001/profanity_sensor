from __future__ import annotations

import numpy as np

from . import config


# ---------------------------------------------------------------------------
# Beep generation
# ---------------------------------------------------------------------------

def tone_beep(
    duration_s: float,
    freq: float = 1000.0,
    gain: float = 0.3,
    fade_ms: float = 5.0,
    *,
    sample_rate: int = config.SAMPLE_RATE,
) -> np.ndarray:
    """
    Generate a sine-wave beep with short fade-in and fade-out to prevent
    clicks at the edges.

    Args:
        duration_s: Length of the beep in seconds.
        freq:       Frequency in Hz (default 1 kHz).
        gain:       Peak amplitude (0–1).
        fade_ms:    Fade-in / fade-out length in milliseconds.

    Returns:
        float32 array of length int(duration_s * SAMPLE_RATE).
    """
    n = round(duration_s * sample_rate)
    if n == 0:
        return np.empty(0, dtype=np.float32)

    t = np.arange(n) / sample_rate
    wave = np.sin(2.0 * np.pi * freq * t) * gain

    # Apply short linear fade to avoid clicks
    fade_samples = min(int(fade_ms / 1000.0 * sample_rate), n // 2)
    if fade_samples > 0:
        ramp = np.linspace(0.0, 1.0, fade_samples)
        wave[:fade_samples] *= ramp
        wave[-fade_samples:] *= ramp[::-1]

    return wave.astype(np.float32)


# ---------------------------------------------------------------------------
# Segment replacement
# ---------------------------------------------------------------------------

def replace_with_beep(
    audio: np.ndarray,
    start_idx: int,
    end_idx: int,
    gain_floor: float = 0.05,
    *,
    sample_rate: int = config.SAMPLE_RATE,
) -> None:
    """
    Replace audio[start_idx:end_idx] in-place with a volume-matched beep.

    The beep amplitude is scaled to match the RMS of the original segment so
    the censor tone doesn't sound jarring.  *gain_floor* ensures the beep is
    audible even when the original segment is very quiet (e.g. whispered).

    Args:
        audio:      float32 audio array (modified in-place).
        start_idx:  Start sample index (clamped to valid range).
        end_idx:    End sample index (clamped to valid range).
        gain_floor: Minimum beep gain regardless of source RMS.
    """
    start_idx = max(0, start_idx)
    end_idx = min(len(audio), end_idx)

    if end_idx <= start_idx:
        return

    duration_s = (end_idx - start_idx) / sample_rate
    beep = tone_beep(duration_s, sample_rate=sample_rate)

    if len(beep) == 0:
        return

    seg = audio[start_idx:end_idx]

    # Scale beep to match original segment RMS (with floor so it's audible)
    rms_seg = float(np.sqrt(np.mean(seg ** 2) + 1e-9))
    rms_beep = float(np.sqrt(np.mean(beep ** 2) + 1e-9))
    target_gain = max(rms_seg / (rms_beep + 1e-9), gain_floor)
    beep_scaled = beep * target_gain

    audio[start_idx:end_idx] = np.clip(beep_scaled, -0.99, 0.99)


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
