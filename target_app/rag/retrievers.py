"""Other ways to find the right paragraph, to compare with the word-matching search the assistant uses today.

VectorRetriever   meaning-aware: compares the average word vector of the question with that of each paragraph,
                  using spaCy's built-in vectors (no download). Declared in advance: only real, non-stop words are
                  averaged, and the paragraph average is subtracted from every vector before comparing, because raw
                  averages of word vectors all look alike.
HybridRetriever   combines rankings with reciprocal rank fusion (a paragraph scores 1/(60 + rank) in each search).

Both return `Retrieved` objects like the existing retriever and can be asked for the whole ranking.
"""

import numpy as np

from target_app.rag.chunking import Chunk
from target_app.rag.retriever import Retrieved

SPACY_MODEL = "en_core_web_md"
RRF_K = 60


class VectorRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str = SPACY_MODEL, nlp=None) -> None:
        if not chunks:
            raise ValueError("The knowledge base is empty")
        self._chunks = chunks
        self._nlp = nlp if nlp is not None else self._load(model_name)
        raw = np.vstack([self._average(chunk.text) for chunk in chunks])
        self._center = raw.mean(axis=0)
        self._matrix = self._normalise(raw - self._center)

    @staticmethod
    def _load(model_name: str):
        import spacy

        return spacy.load(model_name, disable=["ner", "parser", "tagger", "lemmatizer", "attribute_ruler"])

    def _average(self, text: str) -> np.ndarray:
        vectors = [t.vector for t in self._nlp(text) if t.has_vector and t.is_alpha and not t.is_stop]
        return np.mean(vectors, axis=0) if vectors else np.zeros(self._nlp.vocab.vectors_length)

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

    def rank_all(self, question: str) -> list[Retrieved]:
        """Every paragraph, best first, with its score and no cut-off."""
        query = self._normalise((self._average(question) - self._center)[None, :])[0]
        scores = self._matrix @ query
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [Retrieved(self._chunks[i], round(float(scores[i]), 4)) for i in ranked]

    def retrieve(self, question: str, top_k: int = 3, min_score: float | None = None) -> list[Retrieved]:
        return [item for item in self.rank_all(question)[:top_k] if min_score is None or item.score >= min_score]


class HybridRetriever:
    def __init__(self, retrievers: list, chunks: list[Chunk]) -> None:
        self._retrievers = retrievers
        self._chunks = chunks

    def rank_all(self, question: str) -> list[Retrieved]:
        fused: dict[str, float] = {}
        for retriever in self._retrievers:
            for rank, item in enumerate(retriever.rank_all(question), start=1):
                fused[item.chunk.chunk_id] = fused.get(item.chunk.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        by_id = {c.chunk_id: c for c in self._chunks}
        return [Retrieved(by_id[i], round(fused[i], 6)) for i in sorted(fused, key=lambda chunk_id: fused[chunk_id], reverse=True)]

    def retrieve(self, question: str, top_k: int = 3, min_score: float | None = None) -> list[Retrieved]:
        return [item for item in self.rank_all(question)[:top_k] if min_score is None or item.score >= min_score]
