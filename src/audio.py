import queue
import sys
from typing import Generator

import numpy as np
import sounddevice as sd
import soundfile as sf


def load_wav(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    Load a WAV (or any soundfile-readable format) and return (audio, sample_rate).

    Converts stereo → mono by averaging channels.
    Raises ValueError if the file's native sample rate doesn't match target_sr,
    with a hint to use ffmpeg for resampling.
    """
    audio, sr = sf.read(path, dtype="float32", always_2d=True)

    # Stereo → mono
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    else:
        audio = audio[:, 0]

    if sr != target_sr:
        raise ValueError(
            f"Sample rate mismatch: file is {sr} Hz but model expects {target_sr} Hz.\n"
            f"Resample with ffmpeg:\n"
            f"  ffmpeg -i {path} -ar {target_sr} -ac 1 resampled.wav"
        )

    return audio, sr


def mic_stream(
    sample_rate: int = 16000,
    chunk_size: float = 0.5,
    device: int | str | None = None,
) -> Generator[np.ndarray, None, None]:
    """
    Open the default (or specified) microphone and yield float32 chunks.

    Uses a queue of max 50 items; drops incoming audio when the consumer is
    too slow to avoid unbounded memory growth.  Raises on PortAudioError so
    the caller can show a friendly message.
    """
    chunk_frames = int(sample_rate * chunk_size)
    audio_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=50)

    def _callback(
        indata: np.ndarray,
        frames: int,
        time,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(f"\n[audio] {status}", file=sys.stderr)
        chunk = indata[:, 0].copy()  # first channel, contiguous copy
        try:
            audio_queue.put_nowait(chunk)
        except queue.Full:
            pass  # drop; better to lose audio than block the callback

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            blocksize=chunk_frames,
            device=device,
            channels=1,
            dtype="float32",
            callback=_callback,
        ):
            while True:
                chunk = audio_queue.get()
                if chunk is None:
                    break
                yield chunk
    except sd.PortAudioError as exc:
        raise RuntimeError(
            f"Could not open microphone: {exc}\n"
            "Check that a microphone is connected and not in use by another app."
        ) from exc
