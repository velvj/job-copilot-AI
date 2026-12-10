from rag.answer import hybrid_search
from rag.search import vector_search

for q in [
    "FastAPI",
    "remote role",
    "LangChain experience",
    "Bangalore office",
    "5+ years",
]:
    print(q)
    print("  vector:", [h["source"] for h in vector_search(q)])
    print("  hybrid:", [h["source"] for h in hybrid_search(q)])
