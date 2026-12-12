"""Knowledge-base retriever: chunks kb/*.md by section, embeds with MiniLM, searches top-k.

Uses faiss (IndexFlatIP) when installed, otherwise an exact NumPy inner-product search.
Both give the same ranking because the embeddings are L2-normalised (inner product = cosine).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:  # optional dependency
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

KB_DIR = Path(__file__).parent / "kb"


@dataclass
class Chunk:
    chunk_id: str   # e.g. "kb/student_visa_work.md#1"
    title: str      # document title (H1)
    heading: str    # section heading (H2)
    source: str     # source URL line
    text: str

    def as_context(self) -> str:
        return f"[{self.title} - {self.heading}] {self.text}"


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """Split each markdown file into one chunk per '## ' section (1-indexed per file)."""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_m = re.search(r"^# (.+)$", raw, re.M)
        src_m = re.search(r"^Source:\s*(.+)$", raw, re.M)
        title = title_m.group(1).strip() if title_m else path.stem
        source = src_m.group(1).strip() if src_m else ""
        sections = re.split(r"^## ", raw, flags=re.M)[1:]
        for i, sec in enumerate(sections, start=1):
            heading, _, body = sec.partition("\n")
            body = " ".join(body.split())
            if not body:
                continue
            chunks.append(Chunk(f"kb/{path.name}#{i}", title, heading.strip(), source, body))
    return chunks


class Retriever:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 kb_dir: Path = KB_DIR):
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks(kb_dir)
        self.model = SentenceTransformer(embedding_model, device="cpu")
        texts = [f"{c.title}. {c.heading}. {c.text}" for c in self.chunks]
        emb = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False).astype("float32")
        self.emb = emb
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(emb)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=False).astype("float32")
        if self.index is not None:
            scores, ids = self.index.search(q, k)
            pairs = list(zip(ids[0].tolist(), scores[0].tolist()))
        else:
            sims = (self.emb @ q[0])
            # stable ordering: highest score first, ties broken by chunk index
            order = np.lexsort((np.arange(len(sims)), -sims))[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [(self.chunks[i], s) for i, s in pairs]


if __name__ == "__main__":
    import sys

    r = Retriever()
    print(f"{len(r.chunks)} chunks indexed")
    for c, s in r.search(" ".join(sys.argv[1:]) or "How many hours can I work?"):
        print(f"{s:.3f} {c.chunk_id} {c.heading}")
