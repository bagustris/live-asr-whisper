"""Run with: python -m pytest"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import main  # noqa: E402
from asr_engine import resample  # noqa: E402
from config import Config  # noqa: E402
from streaming import StreamingBuffer  # noqa: E402

SR = 16000
SPEECH = np.full(SR // 2, 0.1, dtype=np.float32)
SILENCE = np.zeros(SR // 2, dtype=np.float32)


def make_buffer() -> StreamingBuffer:
    return StreamingBuffer(
        sample_rate=SR, window_size=5.0, silence_threshold=0.01,
        silence_duration=1.0, min_segment_duration=0.3,
    )


def test_silence_is_never_committed():
    buf = make_buffer()
    assert not any(buf.push(SILENCE) for _ in range(20))
    assert not buf.has_speech
    assert buf.duration <= 0.5


def test_one_utterance_is_committed_once():
    buf = make_buffer()
    commits = []
    for chunk in [SILENCE] * 3 + [SPEECH] * 2 + [SILENCE] * 20:
        if buf.push(chunk):
            commits.append(buf.commit())
    assert len(commits) == 1
    assert np.count_nonzero(commits[0]) == 2 * len(SPEECH)


def test_long_speech_is_committed_without_loss():
    buf = make_buffer()
    chunks = [np.full(SR // 2, 0.1 + i / 1000, dtype=np.float32) for i in range(150)]
    heard = set()
    for chunk in chunks:
        if buf.push(chunk):
            heard.update(np.unique(buf.commit()))
    heard.update(np.unique(buf.clear()))
    assert heard == {chunk[0] for chunk in chunks}


def test_slow_partial_decoding_catches_up(monkeypatch):
    # Decoding takes 1.2 s and a chunk is 0.5 s: chunks wait in the queue meanwhile
    clock = [0.0]
    lags = []

    def mic_stream(sample_rate, chunk_size):
        for i in range(1, 61):
            clock[0] = max(clock[0], i * chunk_size)  # the chunk has been recorded
            lags.append(clock[0] - i * chunk_size)
            yield SPEECH

    class SlowEngine:
        def transcribe_stream(self, audio):
            clock[0] += 1.2
            return "hello"

    monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(main, "mic_stream", mic_stream)
    main.run_mic(SlowEngine(), Config())
    assert max(lags) < 2


@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100])
def test_audio_is_resampled_for_whisper(sample_rate):
    t = np.arange(sample_rate) / sample_rate
    audio = resample(np.sin(2 * np.pi * 440 * t).astype(np.float32), sample_rate)
    assert abs(len(audio) - 16000) <= 32
    spectrum = np.abs(np.fft.rfft(audio, 16000))
    assert spectrum.argmax() == 440
