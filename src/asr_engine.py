"""
ASR engine backed by faster-whisper (CTranslate2, int8 quantization).

Why faster-whisper over alternatives:
  - ONNX Runtime: lighter dependency but no beam search, lower accuracy
  - Vosk: fast & offline but noticeably lower accuracy on English
  - Sherpa-ONNX: good streaming support but complex C++ build deps
  - faster-whisper: 2–4× faster than openai-whisper on CPU, int8 halves RAM,
    best accuracy/speed tradeoff with no GPU required
"""

import av
import numpy as np
from dataclasses import dataclass
from typing import Generator

from faster_whisper import WhisperModel


MODEL_SAMPLE_RATE = 16000  # Whisper takes any array as 16 kHz audio


def resample(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono float32 audio to the 16 kHz that Whisper expects."""
    if sample_rate == MODEL_SAMPLE_RATE or len(audio) == 0:
        return audio
    frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = sample_rate
    resampler = av.AudioResampler(format="flt", layout="mono", rate=MODEL_SAMPLE_RATE)
    frames = resampler.resample(frame) + resampler.resample(None)  # None flushes
    return np.concatenate([f.to_ndarray().reshape(-1) for f in frames])


@dataclass
class Segment:
    start: float
    end: float
    text: str


class ASREngine:
    def __init__(
        self,
        model_name: str,
        threads: int,
        language: str,
        sample_rate: int = MODEL_SAMPLE_RATE,
    ) -> None:
        self.sample_rate = sample_rate  # of the audio passed to transcribe_*()
        self.language = language or None  # None → auto-detect
        self.model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
        )
        self._warmup()

    def _warmup(self) -> None:
        """Run a silent dummy inference so the first real call isn't slow."""
        dummy = np.zeros(16000, dtype=np.float32)  # 1 s of silence
        list(self.model.transcribe(dummy, beam_size=1, language=self.language)[0])

    def transcribe_stream(self, audio: np.ndarray) -> str:
        """
        Fast partial decode for streaming display.

        beam_size=1 and no initial_prompt gives the lowest latency at the cost
        of some accuracy — acceptable for a live partial preview that will be
        overwritten when the segment commits.
        """
        if len(audio) == 0:
            return ""
        segments, _ = self.model.transcribe(
            resample(audio, self.sample_rate),
            beam_size=1,
            language=self.language,
            without_timestamps=True,
        )
        parts = [seg.text.strip() for seg in segments]
        return " ".join(parts)

    def transcribe_full(self, audio: np.ndarray, beam_size: int = 5) -> list[Segment]:
        """
        High-quality decode for wav-file mode, with timestamps.

        Uses the configured beam_size (default 5) for better accuracy.
        Returns a list of Segment dataclasses so callers don't depend on the
        faster-whisper internal NamedTuple.
        """
        if len(audio) == 0:
            return []
        segments, _ = self.model.transcribe(
            resample(audio, self.sample_rate),
            beam_size=beam_size,
            language=self.language,
            without_timestamps=False,
        )
        return [Segment(s.start, s.end, s.text.strip()) for s in segments]
