from pypdf import PdfReader
from rag.chunker import chunk_text
from rag.store import ROOT, collection, embed

JOBS_DIR = ROOT / "data" / "jobs"


def read_doc(path):
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def ingest(size=1200, overlap=200, name="jobs"):
    ids, docs, metas = [], [], []
    for path in sorted(JOBS_DIR.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        for i, chunk in enumerate(chunk_text(read_doc(path), size, overlap)):
            ids.append(f"{path.name}#{i}")
            docs.append(chunk)
            metas.append({"source": path.name, "chunk": i})
    collection(name).upsert(
        ids=ids, documents=docs, embeddings=embed(docs), metadatas=metas
    )
    print(
        f"Stored {len(ids)} chunks from {len({m['source'] for m in metas})} files in '{name}'"
    )


if __name__ == "__main__":
    ingest()
