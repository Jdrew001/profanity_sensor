from __future__ import annotations

import argparse
import logging
import sys

from censor_stream.processor import CensorLoop
from censor_stream.utils import list_devices


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="censor_stream",
        description="Real-time microphone profanity censor via faster-whisper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Model / device ────────────────────────────────────────────────────
    p.add_argument(
        "--model", default="tiny",
        help="Whisper model size: tiny | base | small | medium | large-v3",
    )
    p.add_argument(
        "--device", default="cpu", choices=["cpu", "cuda"],
        help="Device for ASR inference.",
    )

    # ── Audio devices ─────────────────────────────────────────────────────
    p.add_argument(
        "--input-id", type=int, default=None, metavar="ID",
        help="Sounddevice input device ID (see --print-devices).",
    )
    p.add_argument(
        "--output-id", type=int, default=None, metavar="ID",
        help="Sounddevice output device ID (see --print-devices).",
    )
    p.add_argument(
        "--print-devices", action="store_true",
        help="List available audio devices and exit.",
    )

    # ── Timing ───────────────────────────────────────────────────────────
    p.add_argument(
        "--latency-ms", type=int, default=600, metavar="MS",
        help=(
            "Playback delay (ms).  Increase for more detection headroom "
            "(fewer misses); decrease for a snappier feel."
        ),
    )
    p.add_argument(
        "--chunk-ms", type=int, default=500, metavar="MS",
        help="Minimum time between successive ASR analyses (ms).",
    )
    p.add_argument(
        "--window-ms", type=int, default=2000, metavar="MS",
        help="Length of the audio window sent to ASR (ms).",
    )

    # ── Detection tuning ──────────────────────────────────────────────────
    p.add_argument(
        "--pad-ms", type=float, default=None, metavar="MS",
        help=(
            "Extra padding (ms) added on each side of a detected word span "
            "before beeping.  Overrides config.CENSOR_PAD_S."
        ),
    )

    # ── Debug / development ───────────────────────────────────────────────
    p.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Transcribe and print detections without applying beeps. "
            "Useful for tuning the profanity list."
        ),
    )
    p.add_argument(
        "--no-vad", action="store_true",
        help="Disable the VAD pre-filter and always run ASR (slower, for debugging).",
    )
    p.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )

    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # ── Logging ──────────────────────────────────────────────────────────
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── --print-devices ──────────────────────────────────────────────────
    if args.print_devices:
        print("\n=== Available Audio Devices ===")
        list_devices()
        sys.exit(0)

    # ── Apply --pad-ms override ───────────────────────────────────────────
    if args.pad_ms is not None:
        import censor_stream.config as cfg
        cfg.CENSOR_PAD_S = args.pad_ms / 1000.0

    # ── Validate timing relationships ─────────────────────────────────────
    if args.latency_ms < args.chunk_ms:
        parser.error(
            f"--latency-ms ({args.latency_ms}) must be >= --chunk-ms ({args.chunk_ms}). "
            "Otherwise the delay buffer is too short to patch detected words."
        )

    # ── Run ───────────────────────────────────────────────────────────────
    try:
        app = CensorLoop(args)
        app.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logging.exception("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()