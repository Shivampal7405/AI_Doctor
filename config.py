"""The only place that reads environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    transcribe_model: str
    note_model: str
    groq_api_key: str  # optional free transcription option
    groq_model: str
    groq_note_model: str
    access_code: str  # empty = open, for local use only
    host: str
    port: int


def load_settings() -> Settings:
    load_dotenv(Path(__file__).with_name(".env"))
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        transcribe_model=os.getenv("TRANSCRIBE_MODEL", "").strip() or "gpt-live-transcribe",
        note_model=os.getenv("NOTE_MODEL", "").strip() or "gpt-6.2-sol",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "").strip() or "whisper-large-v3",
        groq_note_model=os.getenv("GROQ_NOTE_MODEL", "").strip() or "openai/gpt-oss-120b",
        access_code=os.getenv("APP_ACCESS_CODE", "").strip(),
        host=os.getenv("HOST", "").strip() or "127.0.0.1",  # hosting needs HOST=0.0.0.0
        port=int(os.getenv("PORT", "").strip() or 8000),
    )
