"""Run from the project folder: python -m tests.test_transcript"""
import asyncio
import json

import httpx
import numpy as np

from transcript.audio import PauseDetector, to_pcm24k
from transcript.chunked import GAP, ChunkedTranscriber
from transcript.session import PREFIX, LiveTranscriber, TranscriptionError


class FakeSocket:
    """Answers each commit the way OpenAI would."""

    def __init__(self):
        self.sent, self.inbox, self.closed = [], asyncio.Queue(), False

    async def send(self, raw):
        message = json.loads(raw)
        self.sent.append(message["type"])
        if message["type"] == "input_audio_buffer.commit":
            await self.inbox.put({"type": PREFIX + "delta", "item_id": "a", "delta": "bukh"})
            await self.inbox.put({"type": PREFIX + "completed", "item_id": "a", "transcript": "bukhar hai"})

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        return json.dumps(await self.inbox.get())


async def main():
    # audio: stereo 48 kHz becomes mono 24 kHz, same loudness
    stereo = np.full((48_000, 2), 16_000, dtype=np.int16)
    pcm, loudness = to_pcm24k(48_000, stereo)
    assert len(pcm) == 24_000 * 2 and 0.48 < loudness < 0.50

    # pauses: silence alone never commits; speech then a pause does
    pauses = PauseDetector()
    assert not any(pauses.feed(0.0, 0.5) for _ in range(40))
    assert [pauses.feed(x, 0.5) for x in (0.1, 0.0, 0.0)] == [False, False, True]

    # session
    socket = FakeSocket()

    async def connect(url, **kwargs):
        return socket

    session = LiveTranscriber("sk-test", "m", connect)
    speech = np.full(12_000, 8_000, dtype=np.int16)
    await session.feed(24_000, speech)
    assert await session.finish() == "bukhar hai"
    assert socket.sent == ["session.update", "input_audio_buffer.append", "input_audio_buffer.commit"]
    assert socket.closed

    try:
        await LiveTranscriber("", "m", connect).feed(24_000, speech)
    except TranscriptionError as error:
        assert "OPENAI_API_KEY" in str(error)
    else:
        raise AssertionError("missing key must fail")

    session.apply({"type": "error", "error": {"code": "bad_model", "message": "secret detail"}})
    assert "bad_model" in session.error and "secret" not in session.error
    # chunked: silence sends nothing; stop sends what was said
    calls = []

    def reply(request):
        calls.append(request)
        return httpx.Response(200, json={"text": " bukhar hai "})

    chunked = ChunkedTranscriber("k", "w", transport=httpx.MockTransport(reply))
    await chunked.feed(24_000, np.zeros(24_000, dtype=np.int16))
    assert await chunked.finish() == "" and not calls
    await chunked.feed(24_000, speech)
    assert await chunked.finish() == "bukhar hai" and len(calls) == 1

    # a failed piece leaves a visible gap
    limited = ChunkedTranscriber("k", "w", transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    await limited.feed(24_000, speech)
    assert await limited.finish() == GAP and "Free limit" in limited.error
    print("all tests passed")


asyncio.run(main())
