"""Run from the project folder: python -m tests.test_soap"""
import asyncio
import json

import httpx

from api.soap import EMPTY, evidence
from soap.writer import KEYS, render, write_note

TEXT = "Teen din se bukhar hai. Dolo 650 din mein teen baar."


async def main():
    answer = {key: [] for key in KEYS}
    answer["chief_complaint"] = [{"text": "Fever for 3 days", "quote": "Teen din se bukhar hai"}]
    answer["examination"] = [{"text": "Throat congested", "quote": "throat laal hai"}]  # never said
    body = {"choices": [{"message": {"content": json.dumps(answer)}}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))

    note = await write_note(TEXT, "sk-test", "m", transport)
    text = render(note)
    lines = text.splitlines()
    assert "    - Fever for 3 days" in lines
    assert "    - Throat congested  [CHECK: not found in transcript]" in lines
    assert "Family history" not in text  # empty sub-headings are left out
    assert lines[lines.index("ASSESSMENT") + 1] == "  Not discussed."
    assert [row[2] == "ok" for row in evidence(note)] == [True, False]
    assert evidence({key: [] for key in KEYS}) == EMPTY
    print("all tests passed")


asyncio.run(main())
