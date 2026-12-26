"""Turns microphone chunks into the audio OpenAI expects, and finds pauses."""
import numpy as np

TARGET_RATE = 24_000


def to_pcm24k(rate: int, samples: np.ndarray) -> tuple[bytes, float]:
    """Return mono 16-bit 24 kHz audio and its loudness (0 to 1)."""
    audio = np.asarray(samples)
    scale = np.iinfo(audio.dtype).max if np.issubdtype(audio.dtype, np.integer) else 1.0
    audio = audio.astype(np.float32) / scale
    if audio.ndim == 2:  # (samples, channels)
        audio = audio.mean(axis=1)
    if audio.size == 0:
        return b"", 0.0
    loudness = float(np.sqrt(np.mean(audio**2)))
    if rate != TARGET_RATE:
        # ponytail: linear resampling, fine for speech. Use a proper filter if accuracy suffers.
        length = round(audio.size * TARGET_RATE / rate)
        audio = np.interp(np.linspace(0, audio.size - 1, length), np.arange(audio.size), audio)
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes(), loudness


class PauseDetector:
    """Says when a sentence should be finalised: after a pause, or after too long without one."""

    # ponytail: fixed loudness threshold; use a real voice detector if a noisy OPD breaks it.
    def __init__(self, threshold: float = 0.015, pause: float = 0.7, longest: float = 15.0):
        self.threshold, self.pause, self.longest = threshold, pause, longest
        self.reset()

    def reset(self) -> None:
        self.spoke, self.quiet, self.length = False, 0.0, 0.0

    def feed(self, loudness: float, seconds: float) -> bool:
        self.length += seconds
        if loudness > self.threshold:
            self.spoke, self.quiet = True, 0.0
        else:
            self.quiet += seconds
        if not self.spoke:
            self.length = 0.0
            return False
        return self.quiet >= self.pause or self.length >= self.longest
