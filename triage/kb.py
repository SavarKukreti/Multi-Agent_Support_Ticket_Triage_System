"""Help-centre knowledge base: hybrid retrieval (BM25 + ChromaDB vectors, fused with RRF).

Articles are Markdown files in data/kb named <ARTICLE-ID>-<slug>.md. Each paragraph is
one chunk, prefixed with the article title so short paragraphs keep their context.
If the dense index can't be built (e.g. the embedding model can't be downloaded), the
retriever logs a warning and falls back to BM25 only.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

_STOP = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "is", "it", "my", "i", "me",
    "we", "our", "you", "your", "with", "at", "be", "this", "that", "was", "are", "has", "have",
    "can", "do", "how", "not", "no", "from", "by", "as", "if", "please",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    article_id: str
    title: str
    text: str


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        m = re.match(r"([A-Z]+-\d+)", path.stem)
        article_id = m.group(1) if m else path.stem
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else path.stem
        body = "\n".join(lines[1:]) if lines and lines[0].startswith("#") else raw
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for i, para in enumerate(paras):
            chunks.append(Chunk(f"{article_id}#{i}", article_id, title, f"{title}. {para}"))
    return chunks


class KnowledgeBase:
    def __init__(self, kb_dir: Path, chroma_dir: Path | None = None, dense: bool = True):
        self.chunks = load_chunks(kb_dir)
        if not self.chunks:
            raise ValueError(f"no articles found in {kb_dir}")
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self._by_id = {c.chunk_id: c for c in self.chunks}
        self._collection = None
        if dense:
            try:
                self._collection = self._build_dense(chroma_dir)
            except Exception as exc:  # network/model download failures etc.
                log.warning("dense index unavailable, using BM25 only: %s", exc)

    def _build_dense(self, chroma_dir: Path | None):
        import chromadb

        client = chromadb.PersistentClient(path=str(chroma_dir)) if chroma_dir else chromadb.EphemeralClient()
        col = client.get_or_create_collection("help_articles", metadata={"hnsw:space": "cosine"})
        # Upsert is idempotent, so re-running after editing articles keeps the index in sync.
        col.upsert(
            ids=[c.chunk_id for c in self.chunks],
            documents=[c.text for c in self.chunks],
            metadatas=[{"article_id": c.article_id, "title": c.title} for c in self.chunks],
        )
        stale = set(col.get()["ids"]) - set(self._by_id)
        if stale:
            col.delete(ids=list(stale))
        return col

    @property
    def mode(self) -> str:
        return "hybrid" if self._collection is not None else "bm25"

    def search(self, query: str, k: int = 4, rrf_k: int = 60) -> list[dict]:
        """Top-k chunks, at most one per article, fused by Reciprocal Rank Fusion."""
        pool = max(k * 3, 10)
        rankings: list[list[str]] = []

        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        rankings.append([self.chunks[i].chunk_id for i in order[:pool] if scores[i] > 0])

        if self._collection is not None:
            res = self._collection.query(query_texts=[query], n_results=min(pool, len(self.chunks)))
            rankings.append(res["ids"][0])

        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

        out: list[dict] = []
        seen_articles: set[str] = set()
        for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            c = self._by_id[cid]
            if c.article_id in seen_articles:
                continue
            seen_articles.add(c.article_id)
            out.append({"article_id": c.article_id, "title": c.title, "text": c.text, "score": round(score, 5)})
            if len(out) == k:
                break
        return out
