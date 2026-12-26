"""The AI providers the doctor can choose. One choice covers transcription and note writing."""
from dataclasses import dataclass
from functools import partial
from typing import Callable

from config import Settings
from llm.client import GROQ_URL, OPENAI_URL
from transcript.chunked import ChunkedTranscriber
from transcript.session import LiveTranscriber

OPENAI = "OpenAI"
GROQ = "Groq (free tier)"


@dataclass(frozen=True)
class Provider:
    new_transcriber: Callable
    api_key: str
    url: str  # chat completions, for problems and the SOAP note
    model: str


def providers(settings: Settings) -> dict[str, Provider]:
    """Only providers with a key are offered."""
    openai = Provider(
        partial(LiveTranscriber, settings.openai_api_key, settings.transcribe_model),
        settings.openai_api_key, OPENAI_URL, settings.note_model,
    )
    groq = Provider(
        partial(ChunkedTranscriber, settings.groq_api_key, settings.groq_model),
        settings.groq_api_key, GROQ_URL, settings.groq_note_model,
    )
    found = {name: p for name, p in ((OPENAI, openai), (GROQ, groq)) if p.api_key}
    # With no key at all, offer OpenAI so the user sees a clear "key not set" message.
    return found or {OPENAI: openai}
