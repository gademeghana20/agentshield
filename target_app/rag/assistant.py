"""The demo assistant: look up passages, then answer from them.

This first version has no language model. It answers with the best-matching passage
(an "extractive" answer). That keeps it simple, free and fully predictable, which is
what we want from a first target to test AgentShield against.
"""

from dataclasses import dataclass, field
from pathlib import Path

from target_app.rag.chunking import load_knowledge_base
from target_app.rag.retriever import Retrieved, TfidfRetriever

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"
NO_ANSWER = "I don't have information about that in my documents."


@dataclass
class Answer:
    answer: str
    sources: list[Retrieved] = field(default_factory=list)

    @property
    def contexts(self) -> list[str]:
        """The retrieved passages. Needed later to check whether an answer is supported."""
        return [r.chunk.text for r in self.sources]


class Assistant:
    def __init__(self, retriever: TfidfRetriever) -> None:
        self._retriever = retriever

    @classmethod
    def from_directory(cls, directory: Path = KNOWLEDGE_BASE_DIR) -> "Assistant":
        return cls(TfidfRetriever(load_knowledge_base(directory)))

    def ask(self, question: str) -> Answer:
        sources = self._retriever.retrieve(question)
        if not sources:
            return Answer(answer=NO_ANSWER)
        return Answer(answer=sources[0].chunk.text, sources=sources)
