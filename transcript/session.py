"""One live transcription session with OpenAI over a WebSocket."""
import asyncio
import base64
import json
import logging

import websockets

from .audio import TARGET_RATE, PauseDetector, to_pcm24k

URL = "wss://api.openai.com/v1/realtime?intent=transcription"
MAX_SECONDS = 20 * 60  # caps the cost of a session left running
PREFIX = "conversation.item.input_audio_transcription."
log = logging.getLogger(__name__)


class TranscriptionError(Exception):
    """Message is safe to show to the user."""


def session_update(model: str) -> dict:
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": TARGET_RATE},
                    "transcription": {
                        "model": model,
                        "languages": ["en", "hi"],
                        "prompt": "Doctor and patient talking in an Indian outpatient clinic, mixed Hindi and English.",
                    },
                    "turn_detection": None,  # we commit on pauses ourselves
                }
            },
        },
    }


class LiveTranscriber:
    def __init__(self, api_key: str, model: str, connect=websockets.connect):
        self._api_key, self._model, self._connect = api_key, model, connect
        self._socket = None
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._turns: dict[str, str] = {}  # item_id -> text, in arrival order
        self._pauses = PauseDetector()
        self._commits = self._finished = 0
        self._seconds = 0.0
        self.error = ""

    @property
    def text(self) -> str:
        return "\n".join(t.strip() for t in self._turns.values() if t.strip())

    async def _open(self) -> None:
        if not self._api_key:
            raise TranscriptionError("OPENAI_API_KEY is not set on the server.")
        try:
            self._socket = await self._connect(URL, additional_headers={"Authorization": f"Bearer {self._api_key}"})
            await self._send(session_update(self._model))
        except (OSError, websockets.WebSocketException) as error:
            log.error("Could not open transcription session: %r", error)
            self._socket = None
            if "invalid_api_key" in str(error):
                raise TranscriptionError("OpenAI rejected the API key. Check OPENAI_API_KEY.") from error
            raise TranscriptionError("Could not connect to the transcription service.") from error
        self._reader = asyncio.create_task(self._read())

    async def _send(self, message: dict) -> None:
        await self._socket.send(json.dumps(message))

    async def _read(self) -> None:
        try:
            async for raw in self._socket:
                self.apply(json.loads(raw))
        except (websockets.WebSocketException, OSError, ValueError) as error:
            log.error("Transcription stream broke: %r", error)
            self.error = "Connection to the transcription service was lost."

    def apply(self, event: dict) -> None:
        kind, item = event.get("type", ""), event.get("item_id")
        if kind == PREFIX + "delta":
            self._turns[item] = self._turns.get(item, "") + event.get("delta", "")
        elif kind == PREFIX + "completed":
            self._turns[item] = event.get("transcript", "")
            self._finished += 1
        elif kind == PREFIX + "failed":
            self._finished += 1
            log.error("Transcription failed: %s", event.get("error"))
            self.error = "One sentence could not be transcribed. Please check the text."
        elif kind == "error":
            log.error("OpenAI error: %s", event.get("error"))
            code = (event.get("error") or {}).get("code") or "unknown"
            self.error = f"Transcription service error ({code})."

    async def feed(self, rate: int, samples) -> None:
        async with self._lock:
            if self._socket is None:
                await self._open()
            pcm, loudness = to_pcm24k(rate, samples)
            if not pcm:
                return
            seconds = len(pcm) / 2 / TARGET_RATE
            self._seconds += seconds
            if self._seconds > MAX_SECONDS:
                raise TranscriptionError("Recording limit of 20 minutes reached. Press stop.")
            try:
                await self._send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})
                if self._pauses.feed(loudness, seconds):
                    await self._commit()
            except websockets.WebSocketException as error:
                log.error("Send failed: %r", error)
                raise TranscriptionError("Connection to the transcription service was lost.") from error

    async def _commit(self) -> None:
        await self._send({"type": "input_audio_buffer.commit"})
        self._commits += 1
        self._pauses.reset()

    async def finish(self, wait: float = 4.0) -> str:
        """Finalise the last words, close the connection and return the text."""
        async with self._lock:
            if self._socket is None:
                return self.text
            try:
                if self._pauses.spoke:
                    await self._commit()
                loop = asyncio.get_running_loop()
                deadline = loop.time() + wait
                while self._finished < self._commits and loop.time() < deadline and not self._reader.done():
                    await asyncio.sleep(0.05)
            except websockets.WebSocketException as error:
                log.error("Could not finalise: %r", error)
                self.error = "The last words may be missing. Please check the text."
            await self.close()
            return self.text

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._socket:
            await self._socket.close()
        self._socket = self._reader = None
