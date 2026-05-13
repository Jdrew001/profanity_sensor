# Real-Time Voice Profanity Beeper

This project captures microphone audio, keeps a small playback delay, transcribes short windows with **faster-whisper**, and replaces detected profanity spans with a beep before the audio is sent to the output device.

The code lives in the `censor_stream` package, with `main.py` as the command-line entry point.

> ⚠️ **Notes**
> - Real-time ASR on CPU is heavy. Start with the `tiny` or `base` model; a GPU helps a lot.
> - The latency is intentional. The delay buffer gives Whisper time to detect a word before that audio reaches the output device.
> - If you want to use this with games or voice chat, route the script's output to a virtual microphone such as VB-CABLE, BlackHole, or JACK/PipeWire, then select that device in the app.

## Quick Start

1. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2. Check the available CLI options:
    ```bash
    python main.py --help
    ```

3. List your audio devices:
    ```bash
    python main.py --print-devices
    ```

4. Run the censor loop:
    ```bash
    python main.py --model tiny
    ```

5. Pick specific devices if needed:
    ```bash
    python main.py --model tiny --input-id 1 --output-id 5
    ```

## Troubleshooting with diagnose.py

If the main app is not detecting profanity, or crashes on startup, use the diagnostic tool to identify exactly where the pipeline is failing:

```bash
python diagnose.py
```

The tool steps through the entire detection pipeline:

1. **Imports** — Verifies all dependencies are installed.
2. **Config** — Checks the profanity list and smart patterns are loaded.
3. **Audio Device** — Confirms your microphone and speaker are available.
4. **Recording** — Captures 5 seconds from your mic and checks signal strength.
5. **VAD** — Tests voice activity detection (speech vs. silence).
6. **Whisper** — Loads the model and transcribes the recorded audio.
7. **Token Matching** — Shows which words matched the profanity rules.
8. **Buffer Timing** — Validates that `--latency-ms` and `--window-ms` are compatible.

Each step reports what worked (✓), what didn't (✗), and what to try next. This tool is invaluable for:
- Debugging low mic levels or wrong input device.
- Checking if Whisper is transcribing correctly.
- Finding missing or misspelled profanity entries.
- Validating timing parameters before running the live loop.

## CLI Options

- `--model`: Whisper model size. Good starting values are `tiny`, `base`, or `small`.
- `--device`: ASR device, either `cpu` or `cuda`.
- `--input-id` and `--output-id`: Select specific sounddevice input and output devices.
- `--latency-ms`: Playback delay in milliseconds. Higher values give the model more time to detect profanity.
- `--chunk-ms`: Minimum time between ASR passes.
- `--window-ms`: Length of the audio window sent to ASR.
- `--pad-ms`: Extra padding around detected words before beeping.
- `--dry-run`: Print detections without applying the beep replacement.
- `--no-vad`: Disable voice activity detection and always run ASR.
- `--log-level`: Set logging verbosity.

## How It Works

- Capture 16 kHz mono audio from the microphone with `sounddevice`.
- Hold audio in a delay buffer before playback.
- Analyze overlapping audio windows in the background to get word timestamps.
- Match detected words against the profanity rules in `censor_stream/config.py`.
- Replace the matched span in the delayed buffer with a 1 kHz beep.

## Tuning

- Increase `--latency-ms` if detections are being missed.
- Decrease `--latency-ms` if you want the output to feel more immediate.
- Adjust `--chunk-ms` and `--window-ms` to trade off CPU use, latency, and detection quality.
- Update `PROFANITY_LIST` and `SMART_PATTERNS` in `censor_stream/config.py` if you want to cover regional spellings, leetspeak, or custom phrasing.

## Configuration

The `config.toml` file (optional) lets you override defaults without editing code:

- `sample_rate` — Audio sample rate (default: 16000 Hz).
- `channels` — Number of audio channels (default: 1).
- `censor_pad_s` — Extra padding (seconds) around each detected word before beeping (default: 0.05).
- `profanity_list` — TOML array of words to censor. Only include words exactly as Whisper transcribes them.
- `smart_patterns` — Regex patterns to catch obfuscated or leetspeak variants.

The default `config.toml` includes:
- English profanity.
- Hindi profanity in both Devanagari script and Romanised (Latin) transliteration.
- Smart patterns for common spelling variants (e.g., `f\*ck`, `sh\*t`).

Example: to add a new word, edit `profanity_list` in `config.toml` or call `python main.py --pad-ms 100` to override padding at runtime.

## Limitations

- Whisper can still miss distorted, masked, or shouted profanity.
- Non-English speech may need different word lists or a multilingual model.
- This approach does not do speaker diarization.