from google.genai import types
from llm import generate

prompt = "Give one creative name for an AI job-search app. Reply with the name only."

for temp in (0.0, 0.1):
    names = [
        generate(prompt, types.GenerateContentConfig(temperature=temp)).text.strip()
        for _ in range(5)
    ]
    print(f"temperature={temp}: {names}")
