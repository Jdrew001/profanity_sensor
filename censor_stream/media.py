"""Prepare a local audio or video file for playback with precomputed mutes."""
from __future__ import annotations

import argparse
import math
import os
import string
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import av
from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np

from . import asr, config
from .audio import merge_spans, matches_word

FFMPEG_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RATE = 16000
CORE = 24 * RATE
CONTEXT = 2 * RATE
# FFmpeg normalizes input timestamps to the container start. Use the same gap
# handling for both passes so initial audio offsets and timestamp gaps agree.
CLOCK = "aresample=48000:async=1:first_pts=0"


def aligned_bounds(words, data):
    """Refine English word boundaries against the waveform when the dictionary covers the text."""
    try:
        from pocketsphinx import Decoder
    except ImportError:
        return {}
    tokens = [w.word.strip().lower().strip(string.punctuation) for w in words]
    decoder = Decoder(lm=None, loglevel="ERROR")
    if any(not t or not decoder.lookup_word(t) for t in tokens):
        return {}
    try:
        decoder.set_align_text(" ".join(tokens))
        decoder.start_utt()
        decoder.process_raw(np.clip(data * 32768, -32768, 32767).astype("<i2").tobytes(), False, True)
        decoder.end_utt()
    except RuntimeError:
        return {}
    segments = [s for s in decoder.seg() or () if not s.word.startswith("<")]
    if [s.word for s in segments] != tokens:
        return {}
    return {i: (s.start_frame / 100, (s.end_frame + 1) / 100) for i, s in enumerate(segments)}


def word_spans(model, data, pad_samples):
    words = [w for s in asr.transcribe_audio(model, data) for w in s.words or ()]
    matches = [i for i, w in enumerate(words) if matches_word(w.word) and w.end > w.start]
    bounds = {}
    if matches and model.model.is_multilingual is False:
        bounds = aligned_bounds(words, data)
    for i in matches:
        start, end = words[i].start, words[i].end
        if i in bounds:
            a, b = bounds[i]
            if abs(a - start) <= .25 and abs(b - end) <= .25:
                start, end = min(start, a), max(end, b)
        yield math.floor(start * RATE) - pad_samples, math.ceil(end * RATE) + pad_samples


def scan(stream, model, pad_samples):
    """Decode with left/right context while keeping memory independent of file length."""
    before = b""
    incoming = stream.read(2 * (CORE + CONTEXT))
    position = 0
    spans = []
    while incoming:
        core = min(CORE, len(incoming) // 2)
        data = np.frombuffer(before + incoming, dtype="<i2").astype(np.float32) / 32768
        origin = position - len(before) // 2
        for a, b in word_spans(model, data, pad_samples):
            start, end = origin + a, origin + b
            if end > position and start < position + core:
                spans.append((max(0, start), end))
        before = incoming[:core * 2][-CONTEXT * 2:]
        incoming = incoming[core * 2:] + stream.read(CORE * 2)
        position += core
    return merge_spans(spans)


def filter_audio(spans, directory):
    # Commands run on 5 ms frames. Round outward so the entire match is silent.
    grid = RATE // 200
    ticks = merge_spans([(a // grid, (b + grid - 1) // grid) for a, b in spans])
    if not ticks:
        return CLOCK
    commands = directory / "mute.txt"
    with commands.open("w", encoding="ascii") as handle:
        for begin, end in ticks:
            handle.write(f"{begin / 200:.3f} volume@mute volume 0;\n")
            handle.write(f"{end / 200:.3f} volume@mute volume 1;\n")
    return CLOCK + ",asetnsamples=n=240:p=0,asendcmd=f=mute.txt,volume@mute=1"


def has_video(source):
    with av.open(str(source)) as container:
        if not container.streams.audio:
            raise ValueError("This file has no audio track.")
        video = bool(container.streams.video)
    if video:
        # Uppercase V excludes cover art, including on older PyAV releases
        # that don't expose AVStream.disposition.
        probe = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(source),
                 "-map", "0:V:0", "-c:v", "copy", "-frames:v", "0", "-f", "null", "-"]
        video = subprocess.run(probe, stderr=subprocess.DEVNULL, creationflags=FFMPEG_FLAGS).returncode == 0
    return video


def prepare(source, output, model_name, device, pad_ms):
    source = source.resolve(strict=True)
    video = has_video(source)
    suffix = ".mkv" if video else ".wav"
    output = output or source.with_name(source.stem + ".muted" + suffix)
    output = output.absolute()
    if output.suffix.lower() != suffix:
        raise ValueError(f"Use a {suffix} output for this file.")
    if output.exists():
        raise FileExistsError(f"Choose a new output path. Already exists: {output}")

    model = asr.load_model(model_name, device)
    ffmpeg = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(source)]
    decode = ffmpeg + ["-map", "0:a:0", "-af", CLOCK, "-ar", str(RATE),
                       "-ac", "1", "-f", "s16le", "pipe:1"]
    print("Scanning the first audio track before playback...", flush=True)
    with subprocess.Popen(decode, stdout=subprocess.PIPE) as proc:
        try:
            spans = scan(proc.stdout, model, round(RATE * pad_ms / 1000))
        finally:
            proc.stdout.close()
            if sys.exc_info()[0] is not None:
                proc.terminate()
        if proc.wait():
            raise RuntimeError("FFmpeg could not decode the audio.")

    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        rendered = directory / ("playback" + suffix)
        streams = ["-map", "0:V:0", "-c:v", "copy"] if video else []
        encode = ffmpeg + streams + ["-map", "0:a:0", "-af", filter_audio(spans, directory),
                                     "-c:a", "flac" if video else "pcm_s24le", str(rendered)]
        subprocess.run(encode, cwd=directory, check=True)
        # Publish only a complete file; an existing destination is never replaced.
        if os.name == "nt":
            rendered.rename(output)
        else:
            os.link(rendered, output)
    print(f"Prepared {output} with {len(spans)} mute intervals.", flush=True)
    return output


def main(argv):
    parser = argparse.ArgumentParser(prog="censor-stream media")
    parser.add_argument("file", type=Path, nargs="?", help="Local audio or video file")
    parser.add_argument("--output", type=Path, help="Save a filtered copy without opening a player")
    parser.add_argument("--play", action="store_true", help="Also open the saved copy in the default player")
    parser.add_argument("--model", default="base.en", help="Whisper model (default: base.en)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pad-ms", type=float, default=config.CENSOR_PAD_S * 1000)
    args = parser.parse_args(argv)
    if not math.isfinite(args.pad_ms) or args.pad_ms < 0:
        parser.error("--pad-ms must be finite and nonnegative.")
    if args.file is None:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        try:
            selected = filedialog.askopenfilename(title="Play filtered audio or video")
        finally:
            root.destroy()
        if not selected:
            return
        args.file = Path(selected)
    try:
        if args.output is None:
            from .player import play
            play(args.file, args.model, args.device, args.pad_ms)
            return
        output = prepare(args.file, args.output, args.model, args.device, args.pad_ms)
        if args.play:
            if os.name == "nt":
                os.startfile(output)
            else:
                subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", output], check=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
