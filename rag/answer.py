import json
import re
import sys
import time
from pathlib import Path

from google.genai import types
from llm import generate
from rag.search import vector_search
from rag.store import collection
from rank_bm25 import BM25Okapi

PROMPT = """Answer the question using only the sources below.
Cite the source number after each fact, like [2].
If the sources do not contain the answer, say "I don't know".

{sources}

Question: {question}"""


_cache = {}
LOG = Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def keyword_search(question, k=4, name="jobs"):
    data = collection(name).get(include=["documents", "metadatas"])
    bm25 = BM25Okapi([tokenize(d) for d in data["documents"]])
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [
        {
            "id": data["ids"][i],
            "text": data["documents"][i],
            "source": data["metadatas"][i]["source"],
        }
        for i in best
    ]


def hybrid_search(question, k=4):
    """RRF - Reciprocal Rank Fusion: Merge two rankings without comparing their raw scores"""
    fused, by_id = {}, {}
    for results in (
        vector_search(question, k * 2),
        keyword_search(question, k * 2),
    ):
        for rank, hit in enumerate(results):
            fused[hit["id"]] = fused.get(hit["id"], 0) + 1 / (60 + rank)
            by_id[hit["id"]] = hit
    return [by_id[i] for i in sorted(fused, key=fused.get, reverse=True)[:k]]


def answer(question, mode="hybrid", k=4):
    key = (question.strip().lower(), mode)
    if key in _cache:  # repeat question: 0 cost, ~0 ms
        return {**_cache[key], "cached": True}
    t0 = time.perf_counter()
    hits = (
        hybrid_search(question, k) if mode == "hybrid" else vector_search(question, k)
    )
    t1 = time.perf_counter()
    sources = "\n".join(
        f"[{n}] ({h['source']}) {h['text']}" for n, h in enumerate(hits, 1)
    )
    r = generate(
        PROMPT.format(sources=sources, question=question),
        types.GenerateContentConfig(
            system_instruction="You are a careful job-research assistant."
        ),
    )
    t2 = time.perf_counter()
    result = {
        "answer": r.text,
        "sources": [
            {"n": n, "source": h["source"], "id": h["id"]}
            for n, h in enumerate(hits, 1)
        ],
        "timings": {"retrieve_s": round(t1 - t0, 3), "llm_s": round(t2 - t1, 3)},
    }
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "question": question,
                    "chunks": [h["id"] for h in hits],
                    "tokens": r.usage_metadata.total_token_count,
                    **result,
                }
            )
            + "\n"
        )
    _cache[key] = result
    return result
    """  if mode == "hybrid":
        hits = hybrid_search(question, k)
    elif mode == "vector":
        hits = vector_search(question, k)
    else:
        raise ValueError("Unsupported search mode")

    sources = "\n".join(
        f"[{n}] ({h['source']}) {h['text']}" for n, h in enumerate(hits, 1)
    )

    r = generate(
        PROMPT.format(sources=sources, question=question),
        types.GenerateContentConfig(
            system_instruction="You are a careful job-research assistant"
        ),
    )

    return {
        "answer": r.text,
        "sources": [
            {"n": n, "source": h["source"], "id": h["id"]}
            for n, h in enumerate(hits, 1)
        ],
    }"""


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "which jobs ask for FastAPI?"
    result = answer(q)
    print(result["answer"])
    for s in result["sources"]:
        print(f" [{s['n']}] {s['source']} ({s['id']})")
