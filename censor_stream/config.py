from __future__ import annotations

import pathlib
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Defaults (used when no config.toml is present)
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    # --- Audio ---
    "sample_rate": 16000,   # Whisper expects 16 kHz
    "channels": 1,

    # --- Censor span padding (seconds added around each detected word) ---
    "censor_pad_s": 0.05,

    # --- Plain-text profanity list.
    #     Only include words exactly as Whisper would transcribe them.
    #     Do NOT add obfuscated forms (f**k, b!tch) — Whisper never outputs
    #     those; use smart_patterns below for fuzzy matching instead.
    "profanity_list": [
        "fuck", "fucking", "fucked", "fucker", "fucks",
        "shit", "shitting", "shitty",
        "bitch", "bitches",
        "asshole", "assholes",
        "bastard",
        "dick",
        "cunt",
        "motherfucker", "motherfucking",
        "slut",
        "whore",
    ],

    # --- Regex patterns for obfuscated / leetspeak variants.
    #     Each entry is [pattern, canonical_label].
    #     Patterns are matched with re.IGNORECASE | re.FULLMATCH against the
    #     stripped word token (punctuation already removed).
    "smart_patterns": [
        [r"f[\W_]*u[\W_]*c[\W_]*k", "fuck"],
        [r"s[\W_]*h[\W_]*i[\W_]*t", "shit"],
        [r"b[\W_]*i[\W_]*t[\W_]*c[\W_]*h", "bitch"],
        [r"a[\W_]*s[\W_]*s[\W_]*h[\W_]*o[\W_]*l[\W_]*e", "asshole"],
    ],
}

# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _load_toml(path: pathlib.Path) -> dict[str, Any]:
    """Load a TOML file, returning an empty dict on any error."""
    if not path.exists():
        return {}
    try:
        if sys.version_info >= (3, 11):
            import tomllib  # stdlib in 3.11+
            return tomllib.loads(path.read_text(encoding="utf-8"))
        else:
            try:
                import tomli  # pip install tomli
                return tomli.loads(path.read_text(encoding="utf-8"))
            except ModuleNotFoundError:
                print(
                    f"[config] Warning: {path} found but 'tomli' is not installed "
                    "(pip install tomli). Using defaults.",
                    file=sys.stderr,
                )
                return {}
    except Exception as exc:
        print(f"[config] Warning: could not parse {path}: {exc}", file=sys.stderr)
        return {}


def _find_config_toml() -> pathlib.Path:
    """Walk up from this file to find config.toml next to main.py."""
    here = pathlib.Path(__file__).resolve().parent
    for candidate in [here, here.parent]:
        p = candidate / "config.toml"
        if p.exists():
            return p
    return here.parent / "config.toml"  # will not exist → empty dict


# ---------------------------------------------------------------------------
# Merge defaults with any overrides from config.toml
# ---------------------------------------------------------------------------

_overrides = _load_toml(_find_config_toml())
_cfg: dict[str, Any] = {**_DEFAULTS, **_overrides}

# ---------------------------------------------------------------------------
# Public constants (imported directly by other modules)
# ---------------------------------------------------------------------------

SAMPLE_RATE: int   = int(_cfg["sample_rate"])
CHANNELS: int      = int(_cfg["channels"])
CENSOR_PAD_S: float = float(_cfg["censor_pad_s"])

# Sets / lists used at runtime
PROFANITY_LIST: frozenset[str] = frozenset(
    w.strip().lower() for w in _cfg["profanity_list"]
)

# List of (raw_pattern_str, canonical_label) — compiled in processor.py
SMART_PATTERNS: list[tuple[str, str]] = [
    (str(p), str(c)) for p, c in _cfg["smart_patterns"]
]