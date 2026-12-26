"""Precision and recall of each retrieval method on data/golden.json. Run: python -m rag.evaluate"""
import asyncio
import json
from functools import partial

from config import load_settings
from llm.client import OPENAI_URL

from .documents import DATA, formulary
from .retriever import Index, rerank
from .vectorstore import DB_PATH

K = 5


def score(found: list[str], relevant: set[str]) -> dict[str, float]:
    hits = [name in relevant for name in found[:K]]
    first = next((i for i, hit in enumerate(hits) if hit), None)
    return {
        "precision@1": float(bool(hits) and hits[0]),
        f"precision@{K}": sum(hits) / K,
        f"recall@{K}": len(relevant & set(found[:K])) / len(relevant),
        "MRR": 0.0 if first is None else 1 / (first + 1),
    }


def mean(rows: list[dict]) -> dict:
    return {key: round(sum(r[key] for r in rows) / len(rows), 3) for key in rows[0]}


async def evaluate(index: Index, golden: list[dict], api_key: str, model: str) -> dict:
    present = {p.drug for p in index.passages}
    cases = [(g["q"], set(g["relevant"]) & present) for g in golden]
    cases = [(q, relevant) for q, relevant in cases if relevant]
    reranker = partial(rerank, api_key=api_key, model=model, url=OPENAI_URL)

    async def semantic(q):
        return [index.passages[i] for i in (await index.dense(q, api_key))[:K]]

    async def keyword(q):
        return [index.passages[i] for i in index.bm25.rank(q)[:K]]

    async def searched(q, **options):
        return (await index.search(q, K, **options))[0]

    methods = {"BM25": keyword}
    if api_key:
        methods |= {
            "semantic": semantic,
            "hybrid": partial(searched, embed_key=api_key, exact=False),
            "hybrid + rerank": partial(searched, embed_key=api_key, reranker=reranker, exact=False),
            "full (with drug-name filter)": partial(searched, embed_key=api_key, reranker=reranker),
        }
    report = {"questions": len(cases), "methods": {}}
    for name, method in methods.items():
        report["methods"][name] = mean([score([p.drug for p in await method(q)], rel) for q, rel in cases])
    return report


def main() -> None:
    settings = load_settings()
    golden = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
    report = asyncio.run(evaluate(Index(formulary(), db_path=DB_PATH), golden, settings.openai_api_key, settings.note_model))
    (DATA / "eval_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
