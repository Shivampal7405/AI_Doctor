"""Run from the project folder: python -m tests.test_rag"""
import asyncio
import tempfile
from pathlib import Path

import httpx
import numpy as np

from llm import ask
from rag.answer import answer
from rag.documents import DocumentError, Passage, chunks, formulary, upload
from rag.evaluate import score
from rag.retriever import BM25, Index, fuse
from rag.vectorstore import VectorStore

PARA = Passage("a", "NFI", 45, "Paracetamol", "Paracetamol. Dose: Adult- 0.5 to 1g every 4 to 6 h, max 4g.", "paracetamol")
PANTO = Passage("b", "NFI", 58, "Pantoprazole", "Pantoprazole. Dose: Adult- 40 mg once daily.", "pantoprazole")


def fake(answer_text, quote="Adult- 0.5 to 1g every 4 to 6 h", supported=True, found=True):
    async def call(prompt, text, schema, parse, api_key, model, url):
        if "supported" in schema["properties"]:
            return {"supported": supported, "relevant": True, "reason": "made up"}
        return {"found": found, "answer": answer_text, "verdict": "not asked",
                "citations": [{"passage": "a", "quote": quote}]}

    return call


async def retries():
    """A short rate limit is waited out; the caller never sees it."""
    seen = []

    def handler(request):
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    assert await ask("p", "a long enough transcript", {}, lambda d: d, "k", "m", httpx.MockTransport(handler)) == {}
    assert len(seen) == 2


async def main():
    await retries()
    assert BM25([PARA.text, PANTO.text]).rank("pantoprazole 40 mg")[0] == 1
    assert fuse([1, 2], [2, 3])[0] == 2

    store = VectorStore(["one", "two", "three"])
    assert not store.ready()
    store.fill(np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32))
    assert store.ready()
    query = np.array([1, 0], dtype=np.float32)
    assert [i for i, _ in store.search(query, {0, 1, 2})] == [0, 1, 2]
    assert [i for i, _ in store.search(query, {2})] == [2]  # the drug filter holds
    assert store.search(query, set()) == []

    index = Index([PARA, PANTO], {"dolo": "paracetamol", "cetirizine": "cetirizine"})
    assert index.explain("Dolo dose") == "Dolo dose (Note: dolo is paracetamol.)"
    assert index.explain("paracetamol dose") == "paracetamol dose"
    found, method = await index.search("Dolo dose")
    assert [p.id for p in found] == ["a"] and method == "BM25"
    assert (await index.search("cetirizine dose"))[0] == []  # never answer with another drug

    async def judged(**kwargs):
        return await answer("paracetamol dose", [PARA], "k", "m", "u", call=fake(**kwargs))

    assert (await judged(answer_text="0.5 to 1g every 4 to 6 h")).shown
    assert "numbers" in (await judged(answer_text="2g every 4 h")).text
    assert "not in the source" in (await judged(answer_text="1g", quote="take 2g")).text
    assert "judge" in (await judged(answer_text="1g", supported=False)).text
    assert not (await judged(answer_text="1g", found=False)).shown

    assert score(["x", "paracetamol"], {"paracetamol"}) == {
        "precision@1": 0.0, "precision@5": 0.2, "recall@5": 1.0, "MRR": 0.5}

    assert len(chunks("word " * 1000)) > 3
    with tempfile.TemporaryDirectory() as folder:
        good = Path(folder, "protocol.txt")
        good.write_text("Clinic protocol: give ORS for diarrhoea.", encoding="utf-8")
        assert upload(str(good))[0].source == "Uploaded: protocol.txt"
        bad = Path(folder, "virus.pdf")
        bad.write_bytes(b"MZ not a pdf")
        try:
            upload(str(bad))
        except DocumentError:
            pass
        else:
            raise AssertionError("fake PDF must be rejected")

    assert len(formulary()) > 400
    print("all tests passed")


asyncio.run(main())
