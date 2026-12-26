"""Run from the project folder: python -m tests.test_problems"""
import asyncio
import json

import httpx

from api.problems import SECTIONS, rows
from llm import LLMError, is_quoted
from problems.extractor import extract_findings

TEXT = "Doctor sahab teen din se bukhar hai. खांसी नहीं है।"
NOTHING = {name: [] for name in SECTIONS}


def reply(status, data=NOTHING):
    body = {"choices": [{"message": {"content": json.dumps(data)}}]}
    return httpx.MockTransport(lambda request: httpx.Response(status, json=body))


async def fails(*args, **kwargs):
    try:
        await extract_findings(*args, **kwargs)
    except LLMError as error:
        return str(error)
    raise AssertionError("expected LLMError")


async def main():
    assert is_quoted("teen din se Bukhar hai!", TEXT)
    assert is_quoted("खांसी नहीं है", TEXT)
    assert not is_quoted("bukha", TEXT)  # part of a word is not evidence
    assert not is_quoted("sugar hai", TEXT)
    assert not is_quoted("", TEXT)

    said = {"name": "Fever", "kind": "complaint", "duration": "3 days", "quote": "bukhar hai"}
    invented = {"name": "Diabetes", "kind": "existing condition", "duration": "", "quote": "sugar hai"}
    found = await extract_findings(TEXT, "sk-test", "m", reply(200, {**NOTHING, "problems": [said, invented]}))
    assert [(p.values["name"], p.verified) for p in found.problems] == [("Fever", True), ("Diabetes", False)]

    table = rows(found.problems, SECTIONS["problems"][1])
    assert table[0] == ["Fever", "complaint", "3 days", "bukhar hai", "ok"]
    assert "not found" in table[1][-1]
    assert rows([], SECTIONS["tests"][1]) == [[""] * 5]

    assert "401" in await fails(TEXT, "sk-test", "m", reply(401))
    assert "Try again" in await fails(TEXT, "sk-test", "m", reply(200, {}))  # reply missing sections
    assert "API key" in await fails(TEXT, "", "m")
    assert "short" in await fails("  hi ", "sk-test", "m")
    print("all tests passed")


asyncio.run(main())
