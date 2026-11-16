"""Structure-aware, character-budgeted chunking.

Chunks are built from *blocks* (paragraphs, list items, code fences) instead of
raw character offsets. This means:

* chunks do not start or end in the middle of a sentence when that can be
  avoided;
* newlines that carry meaning (code, lists, headings) are preserved instead of
  being flattened into a single line;
* a tiny trailing chunk is merged into the previous one rather than being sent
  to an embedding model on its own.
"""

from __future__ import annotations

import re

DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 200

#: A trailing chunk smaller than this fraction of ``chunk_size`` is merged into
#: the previous chunk. Tiny chunks retrieve poorly and waste embeddings.
MIN_TAIL_RATIO = 0.25

_PARAGRAPH_SPLIT = re.compile(r"\n[ \t]*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_HORIZONTAL_WS = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize extraction artifacts without destroying document structure.

    Collapses runs of spaces, strips trailing whitespace per line, and limits
    blank lines to one empty line between blocks. Newlines and leading
    indentation are kept, because they carry meaning in code and lists.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    lines = (_normalize_line(line) for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _normalize_line(line: str) -> str:
    content = line.lstrip(" \t")
    indentation = line[: len(line) - len(content)]
    return f"{indentation}{_HORIZONTAL_WS.sub(' ', content).rstrip()}"


def split_paragraphs(text: str) -> list[str]:
    """Split plain text into paragraph blocks (blank-line separated)."""
    return [
        block.strip() for block in _PARAGRAPH_SPLIT.split(normalize_text(text)) if block.strip()
    ]


def split_layout_paragraphs(text: str) -> list[str]:
    """Split text into paragraph blocks without collapsing alignment.

    Use this for sources whose whitespace carries meaning, such as PDF tables
    and indented code. Internal spaces, tabs, and indentation are preserved;
    only the blank lines that separate blocks are consumed.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    blocks: list[str] = []
    for block in _PARAGRAPH_SPLIT.split(text):
        block = block.strip("\n").rstrip()
        if block.strip():
            blocks.append(block)
    return blocks


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split plain text into overlapping chunks of at most ``chunk_size``."""
    return chunk_blocks(split_paragraphs(text), chunk_size=chunk_size, overlap=overlap)


def chunk_blocks(
    blocks: list[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_tail_ratio: float = MIN_TAIL_RATIO,
) -> list[str]:
    """Pack structural blocks into overlapping chunks.

    ``blocks`` are the smallest units the extractor considers meaningful. A
    block larger than ``chunk_size`` is split at sentence (prose) or line
    (code) boundaries, then by words as a last resort.
    """
    validate_chunking(chunk_size, overlap)

    atoms = [atom for block in blocks for atom in _atoms(block, chunk_size)]
    if not atoms:
        return []

    chunks: list[str] = []
    current = ""
    for atom in atoms:
        candidate = f"{current}\n\n{atom}" if current else atom
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)
        tail = _tail(current, overlap)
        if tail and len(tail) + len(atom) + 2 <= chunk_size:
            current = f"{tail}\n\n{atom}"
        else:
            # The next atom alone fills the budget; do not add overlap on top.
            current = atom

    if current:
        chunks.append(current)

    _merge_tiny_tail(chunks, chunk_size, overlap, min_tail_ratio)
    return chunks


def validate_chunking(chunk_size: int, overlap: int) -> None:
    """Raise ``ValueError`` for parameter combinations that cannot work."""
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(overlap, int) or overlap < 0:
        raise ValueError("overlap must be a non-negative integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def _atoms(block: str, chunk_size: int) -> list[str]:
    block = block.strip()
    if not block:
        return []
    if len(block) <= chunk_size:
        return [block]
    return _split_oversized(block, chunk_size)


def _split_oversized(block: str, chunk_size: int) -> list[str]:
    """Split an oversized block, then re-pack the pieces into atoms."""
    if "\n" in block:
        parts, separator = block.split("\n"), "\n"
    else:
        parts, separator = _SENTENCE_SPLIT.split(block), " "

    pieces: list[str] = []
    for part in parts:
        pieces.extend(_hard_split(part, chunk_size))

    atoms: list[str] = []
    current = ""
    for piece in pieces:
        if not piece.strip():
            continue
        candidate = f"{current}{separator}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                atoms.append(current)
            current = piece
    if current:
        atoms.append(current)
    return atoms


def _hard_split(text: str, limit: int) -> list[str]:
    """Split text that has no sentence/line boundaries at word boundaries."""
    if len(text) <= limit:
        return [text]

    pieces: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind(" ", 0, limit)
        if cut <= 0:
            cut = remaining.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        pieces.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Return the last ``overlap`` characters, starting at a word boundary.

    If the window contains no whitespace the overlap would begin in the middle
    of a word, which produces misleading chunks; in that case there is no
    overlap.
    """
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    match = re.search(r"\s", tail)
    if match is None:
        return ""
    return tail[match.end() :].strip()


def _merge_tiny_tail(
    chunks: list[str], chunk_size: int, overlap: int, min_tail_ratio: float
) -> None:
    if len(chunks) < 2:
        return

    minimum = max(1, int(chunk_size * min_tail_ratio))
    if len(chunks[-1]) >= minimum:
        return

    previous, last = chunks[-2], chunks[-1]
    prefix = _tail(previous, overlap)
    if prefix and last.startswith(prefix):
        last = last[len(prefix) :].lstrip("\n")
    if not last:
        chunks.pop()
        return

    merged = f"{previous}\n\n{last}"
    if len(merged) > chunk_size:
        # Merging would break the budget; a short final chunk is the lesser
        # problem. Leave it in place rather than emitting an oversized chunk.
        return

    chunks[-2] = merged
    chunks.pop()
