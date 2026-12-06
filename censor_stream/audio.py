from __future__ import annotations

import re

from . import config

_PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern, _ in config.SMART_PATTERNS]
_PUNCTUATION = str.maketrans("", "", ".,!?;:\"'")


def normalise_token(raw: str) -> str:
    return raw.strip().lower().translate(_PUNCTUATION)


def matches_word(raw: str) -> bool:
    token = normalise_token(raw)
    if token in config.PROFANITY_LIST:
        return True
    stripped = re.sub(r"[^a-z0-9]", "", token)
    return any(pattern.fullmatch(stripped) for pattern in _PATTERNS)


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
