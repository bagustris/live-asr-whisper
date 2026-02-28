from dataclasses import dataclass, field


@dataclass
class Config:
    # Model settings
    model_name: str = "small"        # tiny/base/small/medium/large-v3 or local path
    threads: int = 4                 # CTranslate2 inter-op threads
    language: str = "en"            # ISO 639-1 language code or None for auto-detect
    beam_size: int = 5              # Beam size for full transcription (wav mode)

    # Audio settings
    sample_rate: int = 16000        # Whisper native sample rate
    chunk_size: float = 0.5         # Seconds of audio per mic callback chunk

    # Streaming / VAD settings
    window_size: float = 5.0        # Rolling decode window in seconds
    silence_threshold: float = 0.01 # RMS energy below this → silence
    silence_duration: float = 1.0   # Seconds of silence before committing segment
    min_segment_duration: float = 0.3  # Minimum buffer length before committing

    # Display
    show_timestamps: bool = False   # Print [start --> end] in wav mode
