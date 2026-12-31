"""Run with: python -m pytest"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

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
