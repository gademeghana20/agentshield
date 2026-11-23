"""Split documents into small, searchable pieces ("chunks")."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "returns.md#2"
    source: str  # file name the text came from
    text: str


def chunk_text(text: str, source: str) -> list[Chunk]:
    """Split markdown into one chunk per paragraph, prefixed with "Title - Section".

    Blocks are separated by blank lines. If a block's first line starts with '#', that
    line is a heading ('# ' is the document title, '##' and deeper are sections). Any
    text after it in the same block is the paragraph, and a heading alone in its block
    applies to the paragraphs that follow it. Carrying the title and section in every
    chunk helps retrieval, because the words in them describe what the paragraph is about.
    """
    chunks: list[Chunk] = []
    title = section = ""
    for block in (b.strip() for b in text.replace("\r\n", "\n").split("\n\n")):
        if not block:
            continue
        if block.startswith("#"):
            first_line, _, rest = block.partition("\n")
            heading = first_line.lstrip("#").strip()
            if first_line.startswith("# "):
                title, section = heading, ""
            else:
                section = heading
            block = rest.strip()
            if not block:
                continue
        label = " - ".join(part for part in (title, section) if part)
        body = f"{label}\n{block}" if label else block
        chunks.append(Chunk(chunk_id=f"{source}#{len(chunks)}", source=source, text=body))
    return chunks


def load_knowledge_base(directory: Path) -> list[Chunk]:
    """Read every .md file in `directory` and return all chunks, in a stable order."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_text(path.read_text(encoding="utf-8"), path.name))
    return chunks
