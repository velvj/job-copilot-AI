import ast
import json
import operator as op
import sys

import numpy as np
from google.genai import types
from llm import generate
from rag.answer import hybrid_search
from rag.store import ROOT, embed

MAX_STEPS = 5  # guardrail: never loop forever
JOBS_DIR = (ROOT / "data" / "jobs").resolve()
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv}


def _calc(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_calc(node.left), _calc(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_calc(node.operand)
    raise ValueError("Only + - * / on numbers are allowed")


def calculator(expression):
    return {
        "result": _calc(ast.parse(expression, mode="eval").body)
    }  # safe: never eval() model output


def search_docs(query):
    return {
        "results": [
            {"source": h["source"], "text": h["text"][:500]}
            for h in hybrid_search(query, 4)
        ]
    }


def score_resume(job_file):
    path = (JOBS_DIR / job_file).resolve()
    if path.parent != JOBS_DIR or not path.is_file():  # blocks ../../.env tricks
        raise FileNotFoundError(
            f"No job file '{job_file}'. Known: {[p.name for p in JOBS_DIR.glob('*.txt')]}"
        )
    resume = (ROOT / "data" / "resume.txt").read_text(encoding="utf-8")
    job_vec, resume_vec = np.array(embed([path.read_text(encoding="utf-8"), resume]))
    return {
        "job_file": job_file,
        "match_percent": round(float(job_vec @ resume_vec) * 100, 1),
    }


TOOLS = {
    "calculator": calculator,
    "search_docs": search_docs,
    "score_resume": score_resume,
}


def schema(prop, desc):
    return {
        "type": "object",
        "properties": {prop: {"type": "string", "description": desc}},
        "required": [prop],
    }


DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_docs",
        description="Search the saved job posts. Use for any question about jobs, companies, skills or requirements.",
        parameters_json_schema=schema(
            "query", "What to look for, like 'jobs needing FastAPI'"
        ),
    ),
    types.FunctionDeclaration(
        name="score_resume",
        description="Score how well the user's resume matches one saved job post. Returns a match percent.",
        parameters_json_schema=schema(
            "job_file", "Exact job file name, like acme_ai_engineer.txt"
        ),
    ),
    types.FunctionDeclaration(
        name="calculator",
        description="Do arithmetic. Use for any math, like salary or percentage calculations.",
        parameters_json_schema=schema("expression", "Arithmetic like 1450000 * 0.18"),
    ),
]
CONFIG = types.GenerateContentConfig(
    system_instruction=(
        "You help a candidate research AI jobs. Use tools when needed and cite job file names. "
        "If a tool returns an error, explain it plainly and suggest what to do."
    ),
    tools=[types.Tool(function_declarations=DECLARATIONS)],
)


def run_agent(question, verbose=True):
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    for step in range(1, MAX_STEPS + 1):
        response = generate(contents, CONFIG)
        if not response.function_calls:  # no tool requested -> final answer
            return {"answer": response.text, "steps": step}
        contents.append(
            response.candidates[0].content
        )  # keep the model's turn (incl. thought signatures)
        parts = []
        for call in response.function_calls:
            args = dict(call.args or {})
            if verbose:
                print(f"[step {step}] {call.name}({args})")
            try:
                if call.name not in TOOLS:  # guardrail: allow-listed tools only
                    raise ValueError(f"Unknown tool {call.name}")
                result = TOOLS[call.name](**args)
            except (
                Exception
            ) as err:  # boundary: send the error back so the model recovers
                result = {"error": f"{type(err).__name__}: {err}"}
            if verbose:
                print(f"         -> {json.dumps(result)[:150]}")
            parts.append(
                types.Part.from_function_response(name=call.name, response=result)
            )
        contents.append(types.Content(role="user", parts=parts))
    return {"answer": "Stopped: step limit reached.", "steps": MAX_STEPS}


if __name__ == "__main__":
    print(
        run_agent(" ".join(sys.argv[1:]) or "Which jobs mention LangChain?")["answer"]
    )
