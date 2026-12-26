"""Near-live transcription for services that take whole audio files, e.g. Whisper on Groq's free tier."""
import asyncio
import io
import logging
import wave

import httpx

from .audio import TARGET_RATE, PauseDetector, to_pcm24k
from .session import MAX_SECONDS, TranscriptionError

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
# Free tiers limit requests per minute, so pieces are kept long.
MIN_PIECE, MAX_PIECE = 12.0, 28.0
GAP = "[part of the conversation could not be transcribed]"
log = logging.getLogger(__name__)


def as_wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(TARGET_RATE)
        out.writeframes(pcm)
    return buffer.getvalue()


class ChunkedTranscriber:
    """Same interface as LiveTranscriber: feed, finish, close, text, error."""

    def __init__(self, api_key: str, model: str, url: str = GROQ_URL, transport: httpx.AsyncBaseTransport | None = None):
        self._api_key, self._model, self._url, self._transport = api_key, model, url, transport
        self._audio = bytearray()
        self._pauses = PauseDetector()
        self._parts: list[str] = []  # one per piece, in speaking order
        self._tasks: set[asyncio.Task] = set()
        self._seconds = 0.0
        self.error = ""

    @property
    def text(self) -> str:
        return "\n".join(p for p in self._parts if p)

    async def feed(self, rate: int, samples) -> None:
        if not self._api_key:
            raise TranscriptionError("The API key for this transcription option is not set on the server.")
        pcm, loudness = to_pcm24k(rate, samples)
        if not pcm:
            return
        seconds = len(pcm) / 2 / TARGET_RATE
        self._seconds += seconds
        if self._seconds > MAX_SECONDS:
            raise TranscriptionError("Recording limit of 20 minutes reached. Press stop.")
        self._audio += pcm
        ready = self._pauses.feed(loudness, seconds)
        if not self._pauses.spoke:
            del self._audio[: -TARGET_RATE * 2]  # keep one second of lead-in, drop older silence
            return
        length = len(self._audio) / 2 / TARGET_RATE
        if (ready and length >= MIN_PIECE) or length >= MAX_PIECE:
            self._cut()

    def _cut(self) -> None:
        audio, self._audio = bytes(self._audio), bytearray()
        self._pauses.reset()
        self._parts.append("")
        task = asyncio.create_task(self._send(len(self._parts) - 1, audio))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send(self, slot: int, pcm: bytes) -> None:
        try:
            async with httpx.AsyncClient(timeout=30, transport=self._transport) as client:
                response = await client.post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    data={"model": self._model, "prompt": "Doctor and patient in an Indian clinic, Hindi and English."},
                    files={"file": ("audio.wav", as_wav(pcm), "audio/wav")},
                )
            response.raise_for_status()
            self._parts[slot] = response.json()["text"].strip()
        except (httpx.HTTPError, ValueError, KeyError, AttributeError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            log.error("Transcription of a piece failed: %s %r", status, error)
            self._parts[slot] = GAP  # a silent hole in a medical transcript would be dangerous
            self.error = "Free limit reached. Switch to the other option." if status == 429 else "A part was not transcribed."

    async def finish(self) -> str:
        if self._pauses.spoke:
            self._cut()
        if self._tasks:
            await asyncio.wait(self._tasks)
        return self.text

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        self._audio.clear()
