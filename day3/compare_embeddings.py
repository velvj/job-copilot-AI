import numpy as np
from google.genai import types
from llm import client
from rag.store import embed as local_embed

notes = [
    "How to reset my router",
    "Best biryani in Hyderabad",
    "Fixing slow WiFi at home",
    "RAG systems with FastAPI and vector databases",
    "Weekend trek near Pune",
    "Python interview questions on decorators",
    "Cheap flights to Goa",
    "Fine-tuning vs prompting for LLMs",
    "Morning running routine",
    "Docker basics for beginners",
]
queries = [
    "my internet keeps dropping",
    "which job wants retrieval experience?",
    "something to eat tonight",
]


def gemini_embed(text, kind):
    # gemini-embedding-2 has no task_type: the task goes in the text prefix
    prefix = (
        "task: search result | query: " if kind == "query" else "title: none | text: "
    )
    res = client.models.embed_content(
        model="gemini-embedding-2",
        contents=prefix + text,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    v = np.array(res.embeddings[0].values)
    return v / np.linalg.norm(v)  # normalize reduced-size vectors


def top3(q_vec, note_vecs):
    scores = note_vecs @ q_vec
    return [(notes[i], round(float(scores[i]), 2)) for i in np.argsort(-scores)[:3]]


local_notes = np.array(local_embed(notes))
gem_notes = np.array(
    [gemini_embed(n, "doc") for n in notes]
)  # one call per text keeps it simple
for q in queries:
    print(f"\nQ: {q}")
    print("  local :", top3(np.array(local_embed([q])[0]), local_notes))
    print("  gemini:", top3(gemini_embed(q, "query"), gem_notes))
print("\ndims -> local:", local_notes.shape[1], "| gemini:", gem_notes.shape[1])
