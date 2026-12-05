import json
from pathlib import Path

from google.genai import types
from llm import generate
from pydantic import BaseModel

PRICE_IN, PRICE_OUT = (
    0.30,
    2.50,
)  # USD per 1M tokens, paid tier of gemini-3.5-flash-lite. Free tier = $0.


class JobPost(BaseModel):
    title: str
    company: str
    skills: list[str]
    remote: bool


config = types.GenerateContentConfig(
    system_instruction="You extract job details. Reply with JSON only.",
    response_mime_type="application/json",
    response_schema=JobPost,  # the model is constrained to this schema
)

total = 0.0
for path in sorted(Path("data/jobs").glob("*.txt")):
    r = generate(path.read_text(encoding="utf-8"), config)
    job = JobPost(**json.loads(r.text))  # the PDF's way: json.loads, then validate
    u = r.usage_metadata
    out = (u.candidates_token_count or 0) + (
        u.thoughts_token_count or 0
    )  # thinking tokens bill as output
    cost = u.prompt_token_count * PRICE_IN / 1e6 + out * PRICE_OUT / 1e6
    total += cost
    print(
        f"{path.name}: {job.title} @ {job.company} | remote={job.remote} | {job.skills[:5]}"
    )
    print(f"   in={u.prompt_token_count} out={out} -> ${cost:.6f} if paid")
print(f"Total if paid: ${total:.5f} (you pay $0)")
