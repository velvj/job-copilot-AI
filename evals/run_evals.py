import json
import time
from pathlib import Path

from google.genai import types
from llm import generate
from pydantic import BaseModel
from rag.answer import answer


class Verdict(BaseModel):
    correct: bool
    reason: str


JUDGE = """You grade an answer from a RAG bot.
Expected: {expected}
Actual: {actual}
Mark correct if the actual answer contains the expected facts (extra detail and citations are fine).
If expected is "I don't know", mark correct only if the actual answer declines to answer.
Give a one-line reason."""


def judge(expected, actual):
    r = generate(
        JUDGE.format(expected=expected, actual=actual),
        types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=Verdict
        ),
    )
    return Verdict.model_validate_json(r.text)


def main():
    cases = json.loads(Path("evals/questions.json").read_text(encoding="utf-8"))
    correct = hits = 0
    for case in cases:
        result = answer(case["question"])
        found = [s["source"] for s in result["sources"]]
        hit = case["source"] is None or case["source"] in found  # retrieval check
        verdict = judge(case["expected"], result["answer"])  # answer check
        correct += verdict.correct
        hits += hit
        print(
            f"{'PASS' if verdict.correct else 'FAIL'} | retrieval={'hit' if hit else 'MISS'} "
            f"| {result['timings']} | {case['question']}\n      {verdict.reason}"
        )
        time.sleep(4)  # stay under free-tier requests/minute
    print(
        f"\nAnswer score: {correct}/{len(cases)} | Retrieval hit rate: {hits}/{len(cases)}"
    )


if __name__ == "__main__":
    main()
