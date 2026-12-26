"""One structured question about a transcript, and the check that an answer was really said."""
import asyncio
import json
import logging
import unicodedata
from typing import Callable

import httpx

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_CHARS = 30_000
RETRIES = 3
MAX_WAIT = 20  # seconds; longer than this is not worth a doctor waiting
log = logging.getLogger(__name__)


class LLMError(Exception):
    """Message is safe to show to the user."""


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait if this is a short per-minute limit, else None."""
    if response.status_code != 429:
        return None
    try:
        wait = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return wait if wait <= MAX_WAIT else None


def strict_object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _plain(text: str) -> str:
    # Keep letters, numbers and marks (Hindi vowel signs are marks); drop punctuation and case.
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split())


def is_quoted(quote: str, transcript: str) -> bool:
    wanted = _plain(quote)
    return bool(wanted) and f" {wanted} " in f" {_plain(transcript)} "


async def ask(
    prompt: str,
    transcript: str,
    schema: dict,
    parse: Callable,
    api_key: str,
    model: str,
    transport: httpx.AsyncBaseTransport | None = None,
    url: str = OPENAI_URL,
):
    """Send the transcript, and return parse(answer). `parse` receives a dict matching `schema`."""
    transcript = transcript.strip()
    if len(transcript) < 10:
        raise LLMError("The transcript is too short.")
    if len(transcript) > MAX_CHARS:
        raise LLMError("The transcript is too long.")
    if not api_key:
        raise LLMError("The API key for this provider is not set on the server.")

    body = {
        "model": model,
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": transcript}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
    }
    try:
        async with httpx.AsyncClient(timeout=90, transport=transport) as client:
            for attempt in range(RETRIES + 1):
                response = await client.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=body)
                wait = _retry_after(response)
                if wait is None or attempt == RETRIES:
                    break
                await asyncio.sleep(wait + attempt)  # later tries leave more room for parallel calls
        response.raise_for_status()
        return parse(json.loads(response.json()["choices"][0]["message"]["content"]))
    except httpx.HTTPStatusError as error:
        log.error("AI service %s: %s", error.response.status_code, error.response.text[:500])
        if error.response.status_code in (413, 429):
            raise LLMError("Usage limit reached for this provider. Wait a minute or switch provider.") from error
        raise LLMError(f"The AI service refused the request ({error.response.status_code}).") from error
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
        log.error("LLM call failed: %r", error)
        raise LLMError("Could not read the consultation. Try again.") from error
