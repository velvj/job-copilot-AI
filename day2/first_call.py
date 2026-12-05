from llm import MODEL, generate

r = generate("Explain what an LLM token is in one sentence.")
print(MODEL, "->", r.text)

u = r.usage_metadata
print(
    "input:",
    u.prompt_token_count,
    "| output:",
    u.candidates_token_count,
    "| thinking:",
    u.thoughts_token_count,
)
