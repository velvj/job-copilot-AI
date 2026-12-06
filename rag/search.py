import sys

from rag.store import collection, embed


def vector_search(question, k=4, source=None, name="jobs"):
    res = collection(name).query(
        query_embeddings=embed([question]),
        n_results=k,
        where={"source": source} if source else None,  # metadata filter
    )

    return [
        {"id": i, "text": d, "source": m["source"], "distance": round(dist, 3)}
        for i, d, m, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "jobs that need vector databases"
    for hit in vector_search(q):
        print(hit["distance"], hit["source"], "|", hit["text"][:80].replace("\n", " "))
