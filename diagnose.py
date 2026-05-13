"""
diagnose.py — Run this to find exactly where censoring is failing.
"""

import sys, time, re, textwrap
import numpy as np

SAMPLE_RATE = 16000
RECORD_SECONDS = 5

SEP = "─" * 60

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

def ok(msg):   print(f"  ✓  {msg}")
def warn(msg): print(f"  ⚠  {msg}")
def fail(msg): print(f"  ✗  {msg}")
def info(msg): print(f"     {msg}")

# ─────────────────────────────────────────────────
# STEP 0 — imports
# ─────────────────────────────────────────────────
section("Step 0 — checking imports")

try:
    import sounddevice as sd
    ok("sounddevice imported")
except ImportError as e:
    fail(f"sounddevice: {e}")
    sys.exit(1)

try:
    import webrtcvad
    ok("webrtcvad imported")
except ImportError as e:
    fail(f"webrtcvad: {e}  →  pip install webrtcvad")
    sys.exit(1)

try:
    from faster_whisper import WhisperModel
    ok("faster_whisper imported")
except ImportError as e:
    fail(f"faster_whisper: {e}  →  pip install faster-whisper")
    sys.exit(1)

try:
    sys.path.insert(0, ".")
    from censor_stream import config, asr as asr_mod
    ok("censor_stream package imported")
except Exception as e:
    fail(f"censor_stream import failed: {e}")
    info("Make sure you run this from the project root (same folder as main.py)")
    sys.exit(1)

# ─────────────────────────────────────────────────
# STEP 1 — config
# ─────────────────────────────────────────────────
section("Step 1 — config")

info(f"SAMPLE_RATE    = {config.SAMPLE_RATE}")
info(f"CENSOR_PAD_S   = {config.CENSOR_PAD_S}")
info(f"PROFANITY_LIST = {len(config.PROFANITY_LIST)} words")
info(f"SMART_PATTERNS = {len(config.SMART_PATTERNS)} patterns")

if len(config.PROFANITY_LIST) == 0:
    fail("PROFANITY_LIST is empty — nothing can ever be detected")
else:
    ok(f"PROFANITY_LIST has {len(config.PROFANITY_LIST)} entries")

# Show a sample
sample = list(config.PROFANITY_LIST)[:6]
info(f"Sample words: {sample}")

# ─────────────────────────────────────────────────
# STEP 2 — audio device
# ─────────────────────────────────────────────────
section("Step 2 — audio device")

try:
    default_in  = sd.query_devices(kind="input")
    default_out = sd.query_devices(kind="output")
    ok(f"Default input:  {default_in['name']}")
    ok(f"Default output: {default_out['name']}")
    if default_in["max_input_channels"] < 1:
        fail("Default input device has no input channels")
except Exception as e:
    fail(f"Could not query audio devices: {e}")

# ─────────────────────────────────────────────────
# STEP 3 — record audio
# ─────────────────────────────────────────────────
section(f"Step 3 — recording {RECORD_SECONDS}s from mic")
print()
print("  >>> Speak now — say a few words (or a swear word to test detection) <<<")
print()

try:
    recorded = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
    )
    for i in range(RECORD_SECONDS, 0, -1):
        print(f"  Recording... {i}s", end="\r")
        time.sleep(1)
    sd.wait()
    print()
    audio_data = recorded[:, 0]
    rms = float(np.sqrt(np.mean(audio_data ** 2)))
    peak = float(np.max(np.abs(audio_data)))
    ok(f"Recorded {len(audio_data)} samples  |  RMS={rms:.4f}  peak={peak:.4f}")

    if rms < 0.001:
        fail("RMS is extremely low — microphone may be muted or wrong device selected")
        info("Run: python main.py --print-devices  and pass --input-id to choose the right mic")
    elif rms < 0.01:
        warn("RMS is low — you may be too far from the mic, or mic gain is low")
    else:
        ok("Audio level looks healthy")
except Exception as e:
    fail(f"Recording failed: {e}")
    sys.exit(1)

# ─────────────────────────────────────────────────
# STEP 4 — VAD
# ─────────────────────────────────────────────────
section("Step 4 — VAD (voice activity detection)")

try:
    vad = asr_mod.load_vad()
    ok("webrtcvad loaded")
except Exception as e:
    fail(f"VAD init failed: {e}")
    sys.exit(1)

has_speech = asr_mod.check_for_speech(vad, audio_data)
if has_speech:
    ok("VAD detected speech in the recording ✓")
else:
    fail("VAD found NO speech in the recording")
    info("This means the asr_thread will always skip transcription.")
    info("Possible causes:")
    info("  • Mic level too low (RMS check above)")
    info("  • Wrong input device — run with --print-devices and --input-id")
    info("  • webrtcvad aggressiveness mode 2 is too strict for your mic")
    info("  • Try running with --no-vad flag to bypass VAD entirely for testing")

# ─────────────────────────────────────────────────
# STEP 5 — Whisper transcription
# ─────────────────────────────────────────────────
section("Step 5 — Whisper ASR transcription")

try:
    print("  Loading tiny Whisper model (may take a moment on first run)...")
    model = asr_mod.load_model("tiny", "cpu")
    ok("Whisper model loaded")
except Exception as e:
    fail(f"Model load failed: {e}")
    sys.exit(1)

try:
    segments = asr_mod.transcribe_audio(model, audio_data)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            words.append(w)

    if not segments:
        warn("Whisper returned no segments at all")
        info("This usually means the audio was too quiet or too short")
    elif not words:
        warn("Whisper returned segments but no word-level timestamps")
        info("word_timestamps=True should be set — check asr.transcribe_audio()")
    else:
        ok(f"Whisper transcribed {len(words)} words with timestamps")
        info("Words detected:")
        for w in words:
            info(f"    [{w.start:.2f}s – {w.end:.2f}s]  '{w.word}'")
except Exception as e:
    fail(f"Transcription failed: {e}")
    sys.exit(1)

# ─────────────────────────────────────────────────
# STEP 6 — token normalisation + profanity matching
# ─────────────────────────────────────────────────
section("Step 6 — token normalisation and profanity matching")

smart_regex = [
    (re.compile(p, re.IGNORECASE), canon)
    for p, canon in config.SMART_PATTERNS
]

matched_any = False
for w in words:
    token = asr_mod.normalise_token(w.word)
    token_stripped = re.sub(r"[^a-z0-9]", "", token)

    in_list   = token in config.PROFANITY_LIST
    in_regex  = any(rgx.fullmatch(token_stripped) for rgx, _ in smart_regex)

    status = "LIST HIT" if in_list else ("REGEX HIT" if in_regex else "clean")
    info(f"  '{w.word}'  →  normalised='{token}'  stripped='{token_stripped}'  [{status}]")
    if in_list or in_regex:
        matched_any = True

if matched_any:
    ok("Profanity detection matched at least one word ✓")
else:
    warn("No profanity detected in this recording")
    info("If you said a swear word and it wasn't caught:")
    info("  • Check the word above — did Whisper transcribe it correctly?")
    info("  • If Whisper wrote 'f***' instead of 'fuck', add it to PROFANITY_LIST in config.toml")
    info("  • If Whisper wrote something unexpected (mishearing), the word is hard to catch automatically")

# ─────────────────────────────────────────────────
# STEP 7 — buffer timing sanity check
# ─────────────────────────────────────────────────
section("Step 7 — buffer timing sanity check")

# Simulate the default args
latency_ms  = 600
chunk_ms    = 500
window_ms   = 2000

delay_samples  = int(SAMPLE_RATE * latency_ms  / 1000)
hop_samples    = int(SAMPLE_RATE * chunk_ms    / 1000)
window_samples = int(SAMPLE_RATE * window_ms   / 1000)

info(f"latency_ms={latency_ms}  →  delay_samples={delay_samples}  ({latency_ms/1000:.1f}s of audio)")
info(f"window_ms={window_ms}   →  window_samples={window_samples}  ({window_ms/1000:.1f}s of audio)")
info(f"chunk_ms={chunk_ms}     →  hop_samples={hop_samples}")

if delay_samples >= window_samples:
    warn(f"latency_ms ({latency_ms}) >= window_ms ({window_ms})")
    info("The word may already have played out before the ASR window containing it is analysed.")
    info("Fix: increase --latency-ms to at least window_ms + chunk_ms, e.g. --latency-ms 2600")
elif delay_samples < hop_samples:
    fail(f"latency_ms ({latency_ms}) < chunk_ms ({chunk_ms}) — buffer too short to ever patch")
else:
    ok(f"Timing looks valid: latency ({latency_ms}ms) < window ({window_ms}ms)")

# Key ratio
headroom_ms = window_ms - latency_ms
info(f"Detection headroom: {headroom_ms}ms — word must be spoken at least {headroom_ms}ms before the window ends to be caught")
if headroom_ms < 300:
    warn("Headroom < 300ms — words near the end of a window may be missed")
    info("Try: --window-ms 3000 --latency-ms 2000")

# ─────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────
section("Summary")

if not has_speech:
    fail("MAIN PROBLEM: VAD blocked all windows — ASR never ran")
    print()
    print("  Quick fix: run with --log-level INFO and speak; if you see")
    print("  no '[CENSOR]' lines, add --no-vad to bypass VAD for testing:")
    print()
    print("    python main.py --model tiny --log-level INFO --no-vad")
    print()
elif not words:
    fail("MAIN PROBLEM: Whisper returned no words — check mic level and model")
    print()
    print("    python main.py --model base --log-level INFO")
    print()
elif not matched_any:
    warn("Pipeline works but no profanity was detected in this sample")
    print()
    print("  Run the main script with INFO logging to see live transcriptions:")
    print()
    print("    python main.py --model tiny --log-level INFO")
    print()
    print("  Watch for '[CENSOR]' lines. If Whisper is transcribing words but")
    print("  they aren't matching, the words need to be added to config.toml.")
else:
    ok("All pipeline stages passed — censoring should be working")
    print()
    print("  If beeps are still missing in real use, the most likely cause is")
    print("  buffer timing. Try increasing latency:")
    print()
    print("    python main.py --model tiny --log-level INFO --latency-ms 2500 --window-ms 3000")