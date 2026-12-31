import numpy as np


def rms_energy(audio: np.ndarray) -> float:
    """Return root-mean-square energy of the audio array."""
    if len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio ** 2)))


class StreamingBuffer:
    """
    Rolling audio buffer for streaming ASR.

    Responsibilities:
      - Accumulate chunks from the microphone.
      - Detect silence via RMS energy and signal when a segment should commit.
      - Provide a sliding decode window (last `window_size` seconds) for partial
        results without re-decoding the entire buffer every time.
      - On commit, retain a short overlap so the next segment can hear the tail
        of the last word and avoid cutoffs.

    A segment is only committed once it contains speech. Whisper invents text for
    pure silence, so silence is neither kept (beyond a short lead-in) nor decoded.

    The buffer is committed at 60 seconds to prevent unbounded memory growth when
    the user speaks for a very long time without pausing.
    """

    MAX_BUFFER_SECONDS = 60.0

    def __init__(
        self,
        sample_rate: int,
        window_size: float,
        silence_threshold: float,
        silence_duration: float,
        min_segment_duration: float,
        overlap: float = 0.3,
    ) -> None:
        self.sample_rate = sample_rate
        self.window_frames = int(window_size * sample_rate)
        self.silence_threshold = silence_threshold
        self.silence_frames_needed = int(silence_duration * sample_rate)
        self.min_segment_frames = int(min_segment_duration * sample_rate)
        self.overlap_frames = int(overlap * sample_rate)
        self.max_frames = int(self.MAX_BUFFER_SECONDS * sample_rate)

        self._buffer: np.ndarray = np.empty(0, dtype=np.float32)
        self._silence_frames: int = 0  # consecutive silent frames seen
        self.has_speech: bool = False  # the current segment contains speech

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push(self, chunk: np.ndarray) -> bool:
        """
        Append `chunk` to the rolling buffer and update silence tracking.

        Returns True when the buffer should be committed (a segment boundary
        has been detected), False otherwise.
        """
        self._buffer = np.concatenate([self._buffer, chunk])

        # Track consecutive silence
        if rms_energy(chunk) < self.silence_threshold:
            self._silence_frames += len(chunk)
        else:
            self._silence_frames = 0
            self.has_speech = True

        if not self.has_speech:
            # Keep the last chunk only: it may hold the soft onset of a word
            self._buffer = self._buffer[-max(self.overlap_frames, len(chunk)) :]
            return False

        # Commit at the hard cap instead of dropping the oldest speech
        if len(self._buffer) >= self.max_frames:
            return True

        has_enough_audio = len(self._buffer) >= self.min_segment_frames
        silence_long_enough = self._silence_frames >= self.silence_frames_needed
        return has_enough_audio and silence_long_enough

    def get_window(self) -> np.ndarray:
        """Return the last `window_size` seconds for a fast partial decode."""
        return self._buffer[-self.window_frames :]

    def get_full(self) -> np.ndarray:
        """Return all buffered audio (used when committing a segment)."""
        return self._buffer.copy()

    def commit(self) -> np.ndarray:
        """
        Commit the current segment and reset the buffer.

        Keeps a short overlap at the tail so the next segment has context for
        words that might have been split across the boundary.

        Returns the audio that was committed.
        """
        committed = self._buffer.copy()
        # Keep overlap for next segment
        if len(self._buffer) > self.overlap_frames:
            self._buffer = self._buffer[-self.overlap_frames :]
        else:
            self._buffer = np.empty(0, dtype=np.float32)
        self._silence_frames = 0
        self.has_speech = False
        return committed

    def clear(self) -> np.ndarray:
        """Flush all buffered audio and return it (used at shutdown)."""
        audio = self._buffer.copy()
        self._buffer = np.empty(0, dtype=np.float32)
        self._silence_frames = 0
        self.has_speech = False
        return audio

    @property
    def duration(self) -> float:
        """Current buffer length in seconds."""
        return len(self._buffer) / self.sample_rate
