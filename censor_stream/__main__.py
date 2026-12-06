from __future__ import annotations

import argparse
import logging
import math
import sys

from .utils import list_devices


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="censor-stream",
        description="Mute live audio. For local files use: censor-stream media FILE [--output PATH].",
    )
    parser.add_argument("--profile", choices=["standard", "windows-fast", "windows-live"],
                        help="Use windows-live for 70 ms buffering or windows-fast for Whisper.")
    parser.add_argument("--source", choices=["system", "mic"],
                        help="Source for the Windows profile (default: system).")
    parser.add_argument("--model", help="Whisper model (default: tiny.en for Windows, tiny otherwise).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Whisper inference device.")
    parser.add_argument("--input-id", type=int, help="Input device ID from --print-devices.")
    parser.add_argument("--output-id", type=int, help="Playback device ID from --print-devices.")
    parser.add_argument("--print-devices", action="store_true", help="List audio devices and exit.")
    parser.add_argument("--latency-ms", type=int, help="Playback buffer in ms (live 70, fast 900, standard 600).")
    parser.add_argument("--chunk-ms", type=int, help="ASR hop (default: 200 on Windows, 500 otherwise).")
    parser.add_argument("--window-ms", type=int, help="ASR window (default: 1200 on Windows, 2000 otherwise).")
    parser.add_argument("--pad-ms", type=float, help="Extra mute padding on each side of a detected word.")
    parser.add_argument("--dry-run", action="store_true", help="Play delayed original audio and show profanity matches.")
    parser.add_argument("--no-vad", action="store_true", help="Analyze every window, including silence.")
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--duration-s", type=float, help="Stop automatically after this many seconds of playback.")
    return parser


def _resolve_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    if args.profile is None:
        args.profile = "standard"
        if args.source == "system":
            whisper_options = (args.model, args.no_vad, args.device != "cpu",
                               args.chunk_ms is not None, args.window_ms is not None)
            args.profile = "windows-fast" if any(whisper_options) else "windows-live"
    live = args.profile == "windows-live"
    fast = args.profile in ("windows-fast", "windows-live")
    if fast and sys.platform != "win32":
        parser.error("The selected Windows profile requires Windows.")
    if args.source is None:
        args.source = "system" if fast else "mic"
    if args.source == "system" and not fast:
        parser.error("--source system requires a Windows profile.")
    if live:
        if args.model or args.device != "cpu" or args.no_vad:
            parser.error("--model, --device cuda and --no-vad apply to Whisper profiles.")
        if args.chunk_ms is None:
            args.chunk_ms = 10
        if args.window_ms is None:
            args.window_ms = 250
        if args.latency_ms is None:
            args.latency_ms = 70
    if args.model is None:
        args.model = "tiny.en" if fast else "tiny"
    if args.latency_ms is None:
        args.latency_ms = 900 if fast else 600
    if args.chunk_ms is None:
        args.chunk_ms = 200 if fast else 500
    if args.window_ms is None:
        args.window_ms = 1200 if fast else 2000
    args.lookahead_ms = 300 if args.profile == "windows-fast" else 0

    minimum = args.chunk_ms + args.lookahead_ms
    if args.chunk_ms <= 0 or args.window_ms < minimum or args.latency_ms < minimum:
        parser.error("Use a positive --chunk-ms and keep --window-ms and --latency-ms "
                     "at least --chunk-ms plus the profile's lookahead (300 ms for windows-fast).")
    if args.pad_ms is not None and (not math.isfinite(args.pad_ms) or args.pad_ms < 0):
        parser.error("--pad-ms must be a finite, nonnegative number.")
    if args.duration_s is not None and (not math.isfinite(args.duration_s) or args.duration_s <= 0):
        parser.error("--duration-s must be a finite, positive number.")
    return args


def main() -> None:
    if sys.argv[1:2] == ["gui"]:
        from .desktop import main as desktop_main
        desktop_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["media"]:
        from . import media
        media.main(sys.argv[2:])
        return
    parser = _build_parser()
    args = parser.parse_args()
    if args.print_devices:
        list_devices()
        return
    _resolve_options(parser, args)

    logging.basicConfig(level=args.log_level, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        from .processor import CensorLoop

        CensorLoop(args).run(args.duration_s)
    except KeyboardInterrupt:
        return
    except Exception as exc:
        logging.error("%s", exc, exc_info=args.log_level == "DEBUG")
        sys.exit(1)


if __name__ == "__main__":
    main()
