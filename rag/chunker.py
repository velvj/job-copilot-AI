def chunk_text(text, size=1200, overlap=200):
    """Overlapping character windows. ~4 chars ≈ 1 token, so 1200 chars ≈ 300 tokens."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap  # overlap keeps a sentence cut at the border findable
    return [c for c in chunks if c]
