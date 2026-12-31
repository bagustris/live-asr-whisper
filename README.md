# live-asr-whisper

*Real-time speech-to-text in your terminal, powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper)*

A minimal, CPU-first streaming ASR application designed for live captioning. Speak into your microphone and see transcriptions appear in real time — perfect for keeping a terminal open at the bottom of your screen so others can read along.

## Features

- 🎙️ **Live microphone streaming** — partial results update in-place, finalized segments scroll into history
- 📄 **Offline WAV transcription** — high-quality batch decoding with optional timestamps
- 🧊 **CPU-optimized** — uses CTranslate2 with int8 quantization, no GPU required
- ⚡ **Low latency** — sliding window decoding, silence-based segmentation, and warmup inference
- 🔧 **Hackable** — clean, type-hinted, modular code ready for experimentation

## Prerequisites

- Python 3.10+
- A working microphone (for live mode)
- [PortAudio](http://www.portaudio.com/) (`sudo apt install libportaudio2` on Ubuntu/Debian)

## Getting started

**1. Clone and set up a virtual environment:**

```bash
git clone https://github.com/<your-username>/live-asr-whisper.git
cd live-asr-whisper
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies:**

```bash
pip install -r src/requirements.txt
```

**3. Run:**

```bash
# Live microphone transcription
python3 src/main.py --mic

# Transcribe a WAV file
python3 src/main.py --wav path/to/audio.wav
```

> [!NOTE]
> The first run downloads the Whisper model (~500 MB for `small`). Subsequent runs use the cached model.

## Usage

```
usage: asr [-h] (--mic | --wav FILE) [--model NAME] [--language LANG]
           [--threads N] [--sample-rate HZ] [--chunk-size SEC]
           [--window-size SEC] [--silence-threshold RMS]
           [--silence-duration SEC] [--beam-size N] [--show-timestamps]
```

| Option | Default | Description |
|---|---|---|
| `--mic` | — | Stream from microphone |
| `--wav FILE` | — | Transcribe a WAV file |
| `--model NAME` | `small` | Model size (`tiny`/`base`/`small`/`medium`/`large-v3`) or local path |
| `--language LANG` | `en` | Language code (e.g. `fr`, `de`) or `auto` for detection |
| `--threads N` | `4` | CTranslate2 CPU threads |
| `--sample-rate HZ` | `16000` | Audio sample rate of the microphone or file (resampled to 16 kHz for Whisper) |
| `--chunk-size SEC` | `0.5` | Microphone chunk duration in seconds |
| `--window-size SEC` | `5.0` | Sliding decode window in seconds |
| `--silence-threshold RMS` | `0.01` | RMS energy below this is silence |
| `--silence-duration SEC` | `1.0` | Seconds of silence before committing a segment |
| `--beam-size N` | `5` | Beam size for WAV-mode transcription |
| `--show-timestamps` | off | Print `[start --> end]` timestamps in WAV mode |

### Examples

```bash
# Fast, lightweight model with more CPU threads
python3 src/main.py --mic --model tiny --threads 8

# French transcription
python3 src/main.py --mic --model small --language fr

# WAV file with timestamps
python3 src/main.py --wav meeting.wav --show-timestamps --beam-size 8

# Auto language detection
python3 src/main.py --mic --language auto
```

## Project structure

```
src/
├── main.py           # CLI entry point and orchestration
├── asr_engine.py     # Model loading, streaming and full inference
├── streaming.py      # Rolling buffer, silence detection, segment commit
├── audio.py          # Microphone input and WAV file loading
├── config.py         # Tunable parameters as a dataclass
└── requirements.txt  # Python dependencies
```

## How it works

1. **Audio capture** — `sounddevice` streams microphone input as float32 chunks into a thread-safe queue.
2. **Buffering** — `StreamingBuffer` accumulates chunks in a rolling buffer (capped at 60 s) and tracks consecutive silence via RMS energy.
3. **Partial decoding** — Every 0.5 s, the last `window_size` seconds are decoded with `beam_size=1` for a fast partial preview that overwrites the current terminal line.
4. **Segment commit** — When silence exceeds `silence_duration`, the full buffer is decoded and printed as a final line. A short overlap is retained for the next segment.
5. **WAV mode** — The entire file is decoded in one pass with a higher beam size for better accuracy, optionally printing timestamps.

> [!TIP]
> For the lowest latency, use `--model tiny --threads 8 --chunk-size 0.2`. Trade accuracy for speed as needed.
