"""Fit per-word PocketSphinx thresholds from a JSONL file of labeled recordings."""
import argparse
import json
from pathlib import Path

import av
import numpy as np

from censor_stream.spotter import StreamingSpotter, _KEYWORDS
from censor_stream.timeline import AnalysisWindow


def decode(path):
    with av.open(str(path)) as media:
        conv = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = [out.to_ndarray().ravel() for frame in media.decode(audio=0)
                  for out in conv.resample(frame)]
        chunks.extend(out.to_ndarray().ravel() for out in conv.resample(None))
    return np.concatenate(chunks)


def observations(detector, signal, targets, epoch):
    """Keep the best in-word score and best off-target score for each recording."""
    signal = np.pad(signal, (4800, 4800 + (-len(signal)) % 160))
    peaks = {}
    for i in range(0, len(signal), 160):
        window = AnalysisWindow(epoch, i, i, i + 160, signal[i:i + 160, None])
        detector.mute_spans(window)
        if max(detector.energy) < 0.008 or not detector.decoder.hyp():
            continue
        for seg in detector.decoder.seg() or ():
            label = seg.word.strip()
            if label in detector.prefixes:
                family, stage = detector.prefixes[label], "prefix"
            elif label in detector.labels:
                family, stage = detector.labels[label][0], "full"
            else:
                continue
            start = detector.pcm_origin / 16000 + seg.start_frame * .01 - .3
            stop = detector.pcm_origin / 16000 + (seg.end_frame + 1) * .01 - .3
            if stop < i / 16000 - .45:
                continue
            matched = any(word == family and stop > a and start < b
                          and i / 16000 - .3 < b + .07 for a, b, word in targets)
            key = (family, stage, matched)
            peaks[key] = max(peaks.get(key, 0), seg.prob)
    return peaks


def fit(records, word, stage):
    pos = [p.get((word, stage, True), 0) for p, labels in records if word in labels]
    neg = [p.get((word, stage, False), 0) for p, _ in records]
    if not pos:
        return 1.01 if stage == "prefix" else 0.0
    # Optimize clip recall against false activations. Penalize speculative mutes
    # more heavily because a short prefix carries less phonetic information.
    candidates = [0.0, 1.01] + [float(np.nextafter(v, np.inf)) for v in neg if v]
    def score(t):
        recall = sum(v > 0 and v >= t for v in pos) / len(pos)
        false = sum(v > 0 and v >= t for v in neg) / len(neg)
        return recall - (6 if stage == "prefix" else 3) * false, -false, -t
    if stage == "prefix" and not any(pos):
        return 1.01
    return max(candidates, key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--background", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    detector = StreamingSpotter(16000, _KEYWORDS, 50)
    backgrounds = [decode(p) for p in args.background]
    rng = np.random.default_rng(19)
    for line in args.manifest.read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(line)
        audio = decode(args.manifest.parent / item["path"])
        signals = [audio]
        if backgrounds:
            noise = backgrounds[rng.integers(len(backgrounds))]
            idx = (np.arange(len(audio)) + rng.integers(len(noise))) % len(noise)
            bed = noise[idx]
            gain = np.sqrt(np.mean(audio**2) / max(1e-8, np.mean(bed**2)))
            signals.append(np.clip(audio + bed * gain * rng.uniform(.12, .4), -1, 1))
        for signal in signals:
            peaks = observations(detector, signal, item["targets"], len(records))
            records.append((peaks, {word for _, _, word in item["targets"]}))
    if not records:
        parser.error("The manifest is empty.")
    result = {w: {stage: fit(records, w, stage) for stage in ("prefix", "full")} for w in _KEYWORDS}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"Fitted {len(result)} word families on {len(records)} examples.")


if __name__ == "__main__":
    main()
