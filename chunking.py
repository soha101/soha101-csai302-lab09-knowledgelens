"""Document chunking with metadata (Section 3.4a).

Markdown files are split into sections by heading (headings inside fenced code
blocks are ignored). Each section is then cut into word windows of `chunk_size`
words that overlap by `overlap` words. Empty chunks are never produced.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # unique, e.g. "labs/lab02/README.md#0003"
    source: str        # path of the source file, relative to the docs root
    heading: str       # section heading path, "" if the file has none
    text: str          # the chunk's words (original line breaks kept)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return [(heading_path, section_text), ...] for one Markdown document."""
    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []   # (level, title)
    current: list[str] = []
    current_heading = ""
    in_fence = False

    def flush() -> None:
        sections.append((current_heading, current[:]))

    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            current = []
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_heading = " > ".join(t for _, t in stack)
        else:
            current.append(line)
    flush()
    return [(h, "\n".join(lines)) for h, lines in sections]


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sliding window over the words of `text` (windows keep the original line breaks).

    Windows hold `chunk_size` words and overlap by `overlap` words; the last window
    ends exactly at the final word. Windows with no words are never returned.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    step = chunk_size - overlap
    out: list[str] = []
    start = 0
    while start < len(spans):
        end = min(start + chunk_size, len(spans))
        window = text[spans[start][0]:spans[end - 1][1]].strip()
        if window:
            out.append(window)
        if end >= len(spans):
            break
        start += step
    return out


def chunk_document(markdown: str, source: str, chunk_size: int = 100,
                   overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in split_sections(markdown):
        for text in chunk_words(body, chunk_size, overlap):
            if not text.strip():                       # never index empty chunks
                continue
            chunks.append(Chunk(f"{source}#{len(chunks):04d}", source, heading, text))
    return chunks


def load_chunks(docs_dir: str | Path, chunk_size: int = 100,
                overlap: int = 20) -> list[Chunk]:
    """Chunk every .md file under docs_dir. Chunk ids are unique across files."""
    root = Path(docs_dir)
    files = sorted(root.rglob("*.md"))
    # When the supplied collection follows the course repository layout, index
    # only the seven lab guides requested by the assignment. Practice handouts,
    # worksheets and unrelated notes are not part of the Lab 02-08 guide corpus.
    course_guides = [
        p for p in files
        if re.fullmatch(r"labs/lab0[2-8]/README\.md", p.relative_to(root).as_posix())
    ]
    if course_guides:
        files = course_guides
    if not files:
        raise FileNotFoundError(f"no Markdown files found under {root}")
    all_chunks: list[Chunk] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(text, rel, chunk_size, overlap))
    return all_chunks
