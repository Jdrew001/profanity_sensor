# Real-Time Profanity Filter

This project mutes detected profanity in Windows desktop audio or a microphone. The `windows-live` profile listens for spoken English keywords on the CPU every 10 ms and buffers 70 ms of audio. The Whisper profiles transcribe longer windows.

Double-click **Start Live Filter.cmd** to open the Windows app. Choose **Desktop audio** or **Microphone**, select your playback device, then start the filter. The signal monitor shows a labeled example until the first session. During a session it shows measured input amplitude, playback delay, and confirmed detections. Stop the filter or close the window to restore the desktop audio route.

![Profanity Sensor desktop app showing the signal monitor, routing controls, and session statistics](docs/live-filter.png)

The command-line entry point is `main.py`. Use `python main.py gui` to open the desktop window from a terminal.

> ⚠️ **Notes**
> - Real-time ASR on CPU is heavy. Start with the `tiny` or `base` model; a GPU helps a lot.
> - The latency is intentional. The delay buffer gives Whisper time to detect a word before that audio reaches the output device.
> - If you want to use this with games or voice chat, route the script's output to a virtual microphone such as VB-CABLE, BlackHole, or JACK/PipeWire, then select that device in the app.

## Windows desktop audio

**Windows executable.** Double-click `Profanity Sensor.exe` to open the app and start filtering desktop audio. It uses the available VB-CABLE route and playback device. **Stop filter** or closing the window restores your previous audio route. If the cable or playback device is missing, the app opens its setup controls. Drop a local audio or video file onto the executable to open the media player instead.

The executable includes Python, the live English recognizer, and FFmpeg. The media player downloads its Whisper model on first use if it is absent from the local cache. To build the single-file executable from source, install the dependencies below, then run these commands from the repository:

```powershell
.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.14,<7"
.\tools\build-windows.ps1
```

The build writes `dist\Profanity Sensor.exe`.

Use 64-bit Python 3.12. Install the virtual audio driver with administrator approval. [VB-CABLE download](https://vb-audio.com/Cable/)

Run these commands from the repository in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --profile windows-live
```

The Windows profile sends the default Windows playback mix through VB-CABLE and plays the filtered stereo audio on the headset. Apps set to **Default** follow the route. If an app uses a fixed playback device, select **Default** or **CABLE Input** in that app. Leave VB-CABLE's **Listen to this device** setting off to avoid a second copy of the audio.

The desktop app shows the VB-CABLE setup guide if the cable endpoints are missing. Microphone and file playback can be used immediately with a connected playback device.

The filter prefers the Razer Raiju V3 Pro when available. Use `--print-devices` to find the Windows WASAPI ID for a different headset and pass it with `--output-id`. Press Ctrl+C to stop and restore the prior Windows playback defaults. After a forced termination, use Windows Sound settings to restore your headset manually.

The live profile uses PocketSphinx's US English acoustic model for ten keyword families. A per-word threshold decides when an early sound can start a temporary mute. A later pronunciation can confirm the word or release audio still in the buffer when a clean alternative wins. Ordinary prefix mutes expire within 125 ms of their trigger. Disabling the base word in `profanity_list` disables its detectors. [PocketSphinx](https://pocketsphinx.readthedocs.io/)

The F-word detector also listens for “holy” and “what the” followed closely by a sustained F sound. It checks the sound at 100 and 140 ms and can mute the audio still waiting in the 70 ms buffer. A competing pronunciation releases the hold. A full keyword match confirms it, and an unconfirmed hold expires within 700 ms of the F sound's onset. A short opening sound can still get through. A clean continuation such as “holy father” can also be briefly clipped.

Use `--profile windows-fast` for the Whisper filter with a 900 ms buffer and the full configured word list. Its first run downloads `tiny.en`. Both Windows profiles accept `--source mic` and `--latency-ms`. Unchecked audio is briefly muted if analysis falls behind. The shutdown report includes capture-to-playback delay estimated from the device timestamps. Desktop routing and headset hardware can add latency beyond this estimate.

## Prerecorded audio and video

Open **Media player** in the desktop app and select **Open file**. You can also double-click `Play Filtered Media.cmd` or drag a file onto that launcher. Press Play in the player. The `media` command uses the browser player when you run it from a terminal. The player analyzes five seconds at a time with up to two seconds of speech context on each side, then sends the filtered stereo audio and video to a player on this PC. It uses `base.en` by default, which downloads on first use. For English recordings, the player also checks recognized word boundaries against the waveform when the pronunciation dictionary covers the transcript. Local playback works independently of VB-CABLE. The streaming player supports linear playback and pause. A saved copy supports seeking in your usual media player.

```powershell
.\.venv\Scripts\python.exe main.py media "movie.mp4"
.\.venv\Scripts\python.exe main.py media "movie.mp4" --output "movie.filtered.mkv" --play
.\.venv\Scripts\python.exe main.py media "song.wav" --output "song.filtered.wav"
```

The saved copy uses the first audio track. A video export copies the first video stream and writes lossless FLAC audio in Matroska. An audio-only export writes PCM WAV. Choose a new destination for each export. Use a multilingual Whisper model such as `--model base` for non-English media. Third-party players, calls, and browser streams routed through the desktop mix use the live detector.

## Calibrating the live detector

Use separate recordings for fitting and evaluation. Each JSONL row names a file relative to the manifest and lists the start time, end time, and base keyword of each target, in seconds. Use an empty list for clean speech. Include similar-sounding words, multiple speakers, and background effects representative of the intended use.

```json
{"path":"dialogue.wav","targets":[[0.53,0.80,"shit"]]}
{"path":"ship.wav","targets":[]}
```

```powershell
.\.venv\Scripts\python.exe -m tools.calibrate train.jsonl --background game.wav --output censor_stream/calibration.json
.\.venv\Scripts\python.exe -m tools.evaluate held-out.jsonl --detail
```

The shipped thresholds were fitted on 42 Microsoft David sentences and 12 US English human pronunciations, each used once clean and once mixed with game music or effects. The held-out set used 42 Microsoft Zira sentences and two additional human pronunciations. At 70 ms buffering, median word coverage across 32 held-out targets rose from 41% to 52%. Five of 12 clean phrases had a false mute longer than 10 ms, up from four, while total clean audio muted fell from 0.87 to 0.75 seconds. With a separate explosion effect mixed in, the false-mute count fell from four phrases to three. These small benchmarks measure the software playback clock. [Human pronunciations](https://commons.wikimedia.org/wiki/Category:English_pronunciation) · [Game audio used for calibration and evaluation](https://github.com/godotengine/godot-demo-projects/tree/281a99f02178db944bcddef39aa694e3bfbe354a/2d/platformer)

## Standard microphone quick start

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

## Microphone troubleshooting with diagnose.py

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
8. **Buffer Timing** — Shows the standard microphone profile's timing assumptions.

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
- `--pad-ms`: Extend the mute on either side of each detected word.
- `--dry-run`: Log detections and play the original audio.
- `--no-vad`: Disable voice activity detection and always run ASR.
- `--log-level`: Set logging verbosity.

## How It Works

- Capture the selected audio with `sounddevice` and delay it at the playback sample rate.
- Resample to 16 kHz mono for analysis and preserve stereo in the Windows playback path.
- Analyze overlapping audio windows in the background and map word timestamps to captured frames.
- Match detected words against the profanity rules in `censor_stream/config.py`.
- Set every playback channel to silence during the matched frames still in the buffer. This also silences music and effects mixed into those frames.

## Tuning

- Increase `--latency-ms` if detections are being missed.
- Decrease `--latency-ms` if you want the output to feel more immediate.
- Adjust `--chunk-ms` and `--window-ms` to trade off CPU use, latency, and detection quality.
- Update `PROFANITY_LIST` and `SMART_PATTERNS` in `censor_stream/config.py` if you want to cover regional spellings, leetspeak, or custom phrasing.

## Configuration

The `config.toml` file (optional) lets you override defaults without editing code:

- `sample_rate` — Standard microphone profile sample rate (default: 16000 Hz).
- `channels` — Standard microphone profile channel count (default: 1).
- `censor_pad_s` — Extra silence (seconds) on each side of a detected word (default: 0.05).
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
