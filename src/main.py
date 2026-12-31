"""
Streaming ASR — entry point.

Usage:
  python3 main.py --mic
  python3 main.py --mic --model tiny --threads 8 --chunk-size 0.2
  python3 main.py --wav audio.wav
  python3 main.py --wav audio.wav --show-timestamps
"""

import argparse
import sys
import time

import soundfile as sf

from asr_engine import ASREngine
from audio import load_wav, mic_stream
from config import Config
from streaming import StreamingBuffer


# ---------------------------------------------------------------------------
# Mic mode
# ---------------------------------------------------------------------------

def run_mic(engine: ASREngine, cfg: Config) -> None:
    """Stream from microphone, print partials in-place, commit on silence."""
    buf = StreamingBuffer(
        sample_rate=cfg.sample_rate,
        window_size=cfg.window_size,
        silence_threshold=cfg.silence_threshold,
        silence_duration=cfg.silence_duration,
        min_segment_duration=cfg.min_segment_duration,
    )

    print("Listening… (Ctrl+C to stop)\n", flush=True)

    last_partial_time = time.monotonic()
    partial_interval = 0.5  # seconds between partial decode attempts

    try:
        for chunk in mic_stream(cfg.sample_rate, cfg.chunk_size):
            should_commit = buf.push(chunk)

            now = time.monotonic()
            if (
                buf.has_speech
                and not should_commit
                and now - last_partial_time >= partial_interval
            ):
                window = buf.get_window()
                if len(window) > 0:
                    text = engine.transcribe_stream(window)
                    if text:
                        # Overwrite the current line — no newline
                        print(f"\r\033[K{text}", end="", flush=True)
                # Counted from the end of decoding: otherwise slow decoding runs on
                # every chunk, falls behind and the full queue drops audio
                last_partial_time = time.monotonic()

            if should_commit:
                audio = buf.commit()
                text = engine.transcribe_stream(audio)
                if text:
                    # Commit: move to next line so it stays in scroll history
                    print(f"\r\033[K{text}", flush=True)
                else:
                    # Silence segment with no speech — just clear the line
                    print("\r\033[K", end="", flush=True)

    except KeyboardInterrupt:
        # Flush whatever is left in the buffer
        had_speech = buf.has_speech
        audio = buf.clear()
        if had_speech and len(audio) / cfg.sample_rate > cfg.min_segment_duration:
            text = engine.transcribe_stream(audio)
            if text:
                print(f"\r\033[K{text}", flush=True)
        print("\nStopped.", flush=True)
    except RuntimeError as exc:  # no microphone, see mic_stream()
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# WAV mode
# ---------------------------------------------------------------------------

def run_wav(engine: ASREngine, cfg: Config, path: str) -> None:
    """Transcribe a WAV file and print results."""
    try:
        audio, _ = load_wav(path, target_sr=cfg.sample_rate)
    except (ValueError, OSError, sf.LibsndfileError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    segments = engine.transcribe_full(audio, beam_size=cfg.beam_size)

    for seg in segments:
        if cfg.show_timestamps:
            print(f"[{seg.start:.2f}s --> {seg.end:.2f}s]  {seg.text}")
        else:
            print(seg.text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="asr",
        description="CPU streaming ASR powered by faster-whisper.",
    )

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mic", action="store_true", help="Stream from microphone")
    mode.add_argument("--wav", metavar="FILE", help="Transcribe a WAV file")

    _default_model = Config().model_name
    p.add_argument(
        "--model",
        default=_default_model,
        metavar="NAME",
        help=f"Model name (tiny/base/small/medium/large-v3) or path (default: {_default_model})",
    )
    p.add_argument(
        "--language",
        default="en",
        metavar="LANG",
        help="Language code, e.g. 'en', 'fr', or 'auto' for detection (default: en)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=4,
        metavar="N",
        help="CTranslate2 CPU threads (default: 4)",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        dest="sample_rate",
        metavar="HZ",
        help="Audio sample rate — must match file/device (default: 16000)",
    )
    p.add_argument(
        "--chunk-size",
        type=float,
        default=0.5,
        dest="chunk_size",
        metavar="SEC",
        help="Microphone chunk duration in seconds (default: 0.5)",
    )
    p.add_argument(
        "--window-size",
        type=float,
        default=5.0,
        dest="window_size",
        metavar="SEC",
        help="Sliding decode window in seconds (default: 5.0)",
    )
    p.add_argument(
        "--silence-threshold",
        type=float,
        default=0.01,
        dest="silence_threshold",
        metavar="RMS",
        help="RMS energy below this is considered silence (default: 0.01)",
    )
    p.add_argument(
        "--silence-duration",
        type=float,
        default=1.0,
        dest="silence_duration",
        metavar="SEC",
        help="Seconds of silence before committing a segment (default: 1.0)",
    )
    p.add_argument(
        "--beam-size",
        type=int,
        default=5,
        dest="beam_size",
        metavar="N",
        help="Beam size for wav-mode transcription (default: 5)",
    )
    p.add_argument(
        "--show-timestamps",
        action="store_true",
        dest="show_timestamps",
        help="Print [start --> end] timestamps in wav mode",
    )

    return p


def _validate(args: argparse.Namespace) -> None:
    if args.threads < 1:
        print("Error: --threads must be >= 1", file=sys.stderr)
        sys.exit(1)
    if args.chunk_size <= 0:
        print("Error: --chunk-size must be > 0", file=sys.stderr)
        sys.exit(1)
    if args.sample_rate not in (8000, 16000, 22050, 44100, 48000):
        print(
            f"Warning: unusual sample rate {args.sample_rate} Hz — "
            "Whisper natively expects 16000 Hz.",
            file=sys.stderr,
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _validate(args)

    language = None if args.language == "auto" else args.language

    cfg = Config(
        model_name=args.model,
        threads=args.threads,
        language=language,
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        window_size=args.window_size,
        silence_threshold=args.silence_threshold,
        silence_duration=args.silence_duration,
        beam_size=args.beam_size,
        show_timestamps=args.show_timestamps,
    )

    print(f"Loading model '{cfg.model_name}' …", flush=True)
    try:
        engine = ASREngine(cfg.model_name, cfg.threads, cfg.language, cfg.sample_rate)
    except Exception as exc:
        print(f"Failed to load model: {exc}", file=sys.stderr)
        sys.exit(1)
    print("Model ready.\n", flush=True)

    if args.mic:
        run_mic(engine, cfg)
    else:
        run_wav(engine, cfg, args.wav)


if __name__ == "__main__":
    main()
