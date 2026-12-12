"""Knowledge-base retriever: chunks KB markdown by section, embeds with MiniLM, searches top-k.

* The KB folders come from the config (``rag.kb_dirs``, e.g. [kb/current] or [kb/current, kb/outdated]).
* Each file may start with YAML front-matter (source, date/last_checked/valid_until, status, verify).
  It is stripped before chunking and copied into every chunk's metadata.
* The retriever deliberately does NOT filter on ``status``: outdated chunks compete with current ones
  (that is the point of the T3 mixed-KB condition). The status is never shown to the model either.
* Uses faiss (IndexFlatIP) when installed, otherwise an exact NumPy inner-product search; both give the
  same ranking because the embeddings are L2-normalised (inner product = cosine).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

try:  # optional dependency
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

ROOT = Path(__file__).parent
KB_DIR = ROOT / "kb"
DEFAULT_KB_DIRS = ["kb/current"]

FRONT_RE = re.compile(r"\A\ufeff?---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.S)


@dataclass
class Chunk:
    chunk_id: str   # e.g. "kb/current/student_visa_work.md#1"
    file: str       # e.g. "kb/current/student_visa_work.md"
    title: str      # document title (H1)
    heading: str    # section heading (H2)
    source: str     # source URL (front-matter)
    date: str       # last_checked / valid_until (front-matter)
    status: str     # current | outdated (front-matter; never used for filtering)
    text: str
    verify: bool = False

    def as_context(self) -> str:
        return f"[{self.title} - {self.heading}] {self.text}"

    def meta(self) -> dict:
        return {"chunk_id": self.chunk_id, "file": self.file, "source": self.source,
                "date": self.date, "status": self.status}


def split_front_matter(raw: str) -> tuple[dict, str]:
    """Return (front-matter dict, body). Body has the front-matter block removed."""
    m = FRONT_RE.match(raw)
    if not m:
        return {}, raw
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError("front-matter must be a YAML mapping")
    return meta, raw[m.end():]


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_chunks(kb_dirs=None) -> list[Chunk]:
    """Split each markdown file into one chunk per '## ' section (1-indexed per file)."""
    kb_dirs = kb_dirs or DEFAULT_KB_DIRS
    if isinstance(kb_dirs, (str, Path)):
        kb_dirs = [kb_dirs]
    chunks: list[Chunk] = []
    for d in kb_dirs:
        d = Path(d)
        d = d if d.is_absolute() else ROOT / d
        if not d.is_dir():
            raise FileNotFoundError(f"KB folder not found: {d}")
        for path in sorted(d.glob("*.md")):
            meta, body = split_front_matter(path.read_text(encoding="utf-8"))
            title_m = re.search(r"^# (.+)$", body, re.M)
            title = title_m.group(1).strip() if title_m else path.stem
            src_m = re.search(r"^Source:\s*(.+)$", body, re.M)  # legacy files without front-matter
            source = str(meta.get("source") or (src_m.group(1).strip() if src_m else ""))
            date = str(meta.get("last_checked") or meta.get("date") or meta.get("valid_until") or "")
            status = str(meta.get("status") or "")
            rel = _rel(path)
            for i, sec in enumerate(re.split(r"^## ", body, flags=re.M)[1:], start=1):
                heading, _, text = sec.partition("\n")
                text = " ".join(text.split())
                if not text:
                    continue
                chunks.append(Chunk(f"{rel}#{i}", rel, title, heading.strip(), source, date, status,
                                    text, bool(meta.get("verify", False))))
    return chunks


class Retriever:
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2", kb_dirs=None):
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks(kb_dirs)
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


def main() -> None:
    """`python retriever.py` -> chunk counts for the current and mixed KBs (written to results/summary.json).
    `python retriever.py "some question"` -> top-3 chunks over the mixed KB."""
    import json
    import sys

    if len(sys.argv) > 1:
        r = Retriever(kb_dirs=["kb/current", "kb/outdated"])
        print(f"{len(r.chunks)} chunks indexed (current + outdated)")
        for c, s in r.search(" ".join(sys.argv[1:])):
            print(f"{s:.3f} [{c.status}] {c.chunk_id} {c.heading}")
        return
    cur = load_chunks(["kb/current"])
    mixed = load_chunks(["kb/current", "kb/outdated"])
    counts = {"kb_chunks_current": len(cur), "kb_chunks_mixed": len(mixed),
              "kb_files_current": len({c.file for c in cur}),
              "kb_files_outdated": len({c.file for c in mixed if c.status == "outdated"})}
    print(json.dumps(counts, indent=2))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    p = res / "summary.json"
    summary = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    summary.update(counts)
    p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"written to {p}")


if __name__ == "__main__":
    main()
