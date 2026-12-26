"""Transcription logic only. Nothing here knows about the web or the screen."""
from .session import LiveTranscriber, TranscriptionError

__all__ = ["LiveTranscriber", "TranscriptionError"]
