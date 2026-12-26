"""Run from the project folder: python -m tests.test_providers"""
from api.providers import GROQ, OPENAI, providers
from config import Settings
from llm.client import GROQ_URL, OPENAI_URL
from transcript.chunked import ChunkedTranscriber
from transcript.session import LiveTranscriber


def settings(openai, groq):
    return Settings(openai, "t", "n", groq, "w", "gn", "", "127.0.0.1", 8000)


assert list(providers(settings("a", ""))) == [OPENAI]
assert list(providers(settings("", "b"))) == [GROQ]
assert list(providers(settings("", ""))) == [OPENAI]

both = providers(settings("a", "b"))
for name, key, url, model, kind in (
    (OPENAI, "a", OPENAI_URL, "n", LiveTranscriber),
    (GROQ, "b", GROQ_URL, "gn", ChunkedTranscriber),
):
    p = both[name]
    assert (p.api_key, p.url, p.model) == (key, url, model)
    assert isinstance(p.new_transcriber(), kind)
print("all tests passed")
