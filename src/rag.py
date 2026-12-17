"""Lightweight Markdown policy chunker and TF-IDF cosine-similarity retriever."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class PolicyChunk:
    source: str
    section: str
    content: str


class PolicyRetriever:
    """Indexes Markdown compliance policies by section and retrieves top-k matches."""

    def __init__(self, policies_dir: Path) -> None:
        self.policies_dir = Path(policies_dir)
        self.chunks: List[PolicyChunk] = self._load_chunks()
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        if self.chunks:
            corpus = [f"{c.section}\n{c.content}" for c in self.chunks]
            self.matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.matrix = None

    def _load_chunks(self) -> List[PolicyChunk]:
        chunks: List[PolicyChunk] = []
        if not self.policies_dir.exists():
            return chunks

        for md_file in sorted(self.policies_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            doc_title = md_file.stem
            current_section = "Overview"
            buffer: List[str] = []

            for raw_line in text.splitlines():
                line = raw_line.strip()
                if line.startswith("# ") and not line.startswith("## "):
                    doc_title = line[2:].strip()
                elif line.startswith("## "):
                    if buffer:
                        chunks.append(
                            PolicyChunk(
                                source=md_file.name,
                                section=f"{doc_title} > {current_section}",
                                content="\n".join(buffer).strip(),
                            )
                        )
                        buffer = []
                    current_section = line[3:].strip()
                elif line:
                    buffer.append(line)

            if buffer:
                chunks.append(
                    PolicyChunk(
                        source=md_file.name,
                        section=f"{doc_title} > {current_section}",
                        content="\n".join(buffer).strip(),
                    )
                )
        return chunks

    def search(self, query: str, top_k: int = 3) -> List[dict]:
        """Return top-k policy chunks ranked by cosine similarity."""
        if not query or not query.strip() or self.matrix is None or not self.chunks:
            return []

        q_vec = self.vectorizer.transform([query.strip()])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results: List[dict] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source": chunk.source,
                    "section": chunk.section,
                    "score": round(score, 4),
                    "snippet": chunk.content,
                }
            )
        return results
