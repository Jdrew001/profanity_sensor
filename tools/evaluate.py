"""Score audible word coverage on a held-out JSONL manifest on the playback clock."""
import argparse
import json
from pathlib import Path

import numpy as np

from censor_stream.config import PROFANITY_LIST
from censor_stream.spotter import StreamingSpotter
from censor_stream.timeline import DelayedAudio
from tools.calibrate import decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--background", type=Path, help="Optional held-out game sound at +12 dB speech-to-noise")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    bed = decode(args.background) if args.background else None
    spot = StreamingSpotter(16000, PROFANITY_LIST, 50)
    timeline = DelayedAudio(1, 1120, 4000, 160, 0)
    out = np.empty((160, 1), dtype=np.float32)
    targets, clean, parts = [], [], []
    pos = 0
    for line in args.manifest.read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(line)
        data = decode(args.manifest.parent / item["path"])
        if bed is not None:
            noise = bed[(pos + np.arange(len(data))) % len(bed)]
            gain = np.sqrt(np.mean(data**2) / max(1e-8, np.mean(noise**2)))
            data = np.clip(data + .25 * gain * noise, -1, 1)
        if not item["targets"]:
            clean.append((pos, pos + len(data)))
        for start, end, word in item["targets"]:
            targets.append((pos + round(start * 16000), pos + round(end * 16000), word))
        data = np.pad(data, (0, 4800 + (-len(data)) % 160))
        parts.append(data)
        pos += len(data)
    samples = np.concatenate(parts)
    muted = np.zeros(len(samples), bool)
    for i in range(0, len(samples), 160):
        block = samples[i:i + 160, None]
        timeline.capture(block)
        window = timeline.newest_window(incremental=True)
        spans = spot.mute_spans(window)
        timeline.complete(window, spans, spot.provisional)
        index = timeline.render(out, mute_unchecked=True)
        if index is not None:
            original = samples[index:index + 160]
            muted[index:index + 160] = (out[:, 0] == 0) & (np.abs(original) > 1e-5)
    covered, leakage = [], []
    for a, b, word in targets:
        cuts = np.flatnonzero(muted[a:b])
        covered.append(muted[a:b].mean())
        leakage.append((cuts[0] if cuts.size else b - a) / 16)
        if args.detail:
            print(word, f"{covered[-1]:.2%}", f"{leakage[-1]:.0f} ms")
    print(f"Targets above 10% coverage: {sum(p > .1 for p in covered)}/{len(targets)}")
    if covered:
        print(f"Median word coverage: {np.median(covered):.1%}; median audible onset: {np.median(leakage):.0f} ms")
    print(f"Clean clips with >10 ms altered: {sum(muted[a:b].sum() > 160 for a,b in clean)}/{len(clean)}")
    if clean:
        seconds = sum(muted[a:b].sum() for a,b in clean) / 16000
        duration = sum(b-a for a,b in clean) / 16000
        print(f"Clean audio muted: {seconds:.3f} s of {duration:.1f} s")


if __name__ == "__main__":
    main()
