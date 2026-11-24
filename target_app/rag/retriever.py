"""Find the chunks most relevant to a question, using TF-IDF word matching.

TF-IDF scores words that are frequent in a chunk but rare across all chunks.
It needs no model download. Later we can add an embedding-based retriever with
the same `retrieve()` method and compare the two.
"""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from target_app.rag.chunking import Chunk


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float  # 0 (no overlap) to 1 (identical wording)


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("The knowledge base is empty")
        self._chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(c.text for c in chunks)

    def retrieve(self, question: str, top_k: int = 3, min_score: float = 0.05) -> list[Retrieved]:
        """Return up to `top_k` chunks, best first, ignoring weak matches."""
        query = self._vectorizer.transform([question])
        scores = linear_kernel(query, self._matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            Retrieved(self._chunks[i], round(float(scores[i]), 4))
            for i in ranked[:top_k]
            if scores[i] >= min_score
        ]

    def rank_all(self, question: str) -> list[Retrieved]:
        """Every paragraph, best first, with its score and no cut-off (used to evaluate the search)."""
        return self.retrieve(question, top_k=len(self._chunks), min_score=-1.0)
