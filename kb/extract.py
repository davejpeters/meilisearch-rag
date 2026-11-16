"""Format-specific extraction into a common, structure-aware representation.

Each extractor returns an :class:`ExtractedDocument`: a title, optional
metadata, and an ordered list of :class:`Section` objects. Sections hold the
smallest structural blocks the format provides (paragraphs, list items, code
fences, page text), so chunking can preserve meaning instead of slicing
characters.

Extraction never silently discards a file: if a PDF has no extractable text or
a file cannot be decoded, :class:`ExtractionError` is raised and the caller
keeps the previously indexed version.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import ebooklib
import pymupdf
from bs4 import BeautifulSoup
from ebooklib import epub
from markdown_it import MarkdownIt

from .chunking import chunk_blocks, split_layout_paragraphs

#: Bump when extraction or chunking output changes. Files whose manifest entry
#: was written by an older version are re-extracted on the next sync.
EXTRACTION_VERSION = 2

SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".md"}

#: Pages with fewer characters than this are reported as suspicious (scanned
#: pages, blank pages, image-only pages).
MIN_PAGE_CHARS = 25

#: A document with fewer characters than this is treated as failed extraction
#: rather than as a valid, nearly empty document.
MIN_DOCUMENT_CHARS = 50

_MARKDOWN = MarkdownIt("commonmark")

_HTML_BLOCK_TAGS = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "blockquote",
    "pre",
    "table",
    "dd",
    "dt",
    "td",
    "th",
    "figcaption",
)


class ExtractionError(RuntimeError):
    """Raised when a file cannot be turned into trustworthy text."""


@dataclass
class Section:
    """A named, ordered part of a document (page, chapter, heading scope)."""

    title: str
    blocks: list[str]
    page: int | None = None


@dataclass
class ExtractedDocument:
    path: Path
    rel_path: str
    source_type: str
    title: str
    sections: list[Section]
    author: str | None = None
    language: str | None = None
    warnings: list[str] = field(default_factory=list)


def source_id(rel_path: str) -> str:
    """Stable identity for a source, derived from its library-relative path.

    Location-based (not content-based) so that edits do not look like a new
    document, and root-relative so that ``Python/introduction.md`` and
    ``Go/introduction.md`` are distinct.
    """
    return hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:32]


def chunk_id(source_id_value: str, index: int) -> str:
    return f"{source_id_value}-{index:05d}"


def hash_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_files(root: Path):
    """Yield supported files deterministically, skipping hidden paths.

    The walk is streamed: only one directory listing is sorted at a time, so a
    large tree is never materialized as a single sorted list.
    """
    for current, dirnames, filenames in os.walk(root):
        current_path = Path(current)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if not name.startswith(".") and not (current_path / name).is_symlink()
        )
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                continue
            yield path


def extract(path: Path, rel_path: str, *, encoding: str | None = None) -> ExtractedDocument:
    """Dispatch to the extractor for ``path``'s extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path, rel_path)
    if suffix == ".epub":
        return extract_epub(path, rel_path)
    if suffix == ".md":
        return extract_markdown(path, rel_path, encoding=encoding)
    raise ExtractionError(f"{path.name}: unsupported file type '{suffix}'")


def build_documents(
    document: ExtractedDocument,
    *,
    chunk_size: int,
    overlap: int,
    indexed_at: int | None = None,
) -> list[dict]:
    """Turn an extracted document into the records Meilisearch will store."""
    source_id_value = source_id(document.rel_path)
    chunked: list[tuple[Section, list[str]]] = []
    total = 0
    for section in document.sections:
        chunks = chunk_blocks(section.blocks, chunk_size=chunk_size, overlap=overlap)
        if chunks:
            chunked.append((section, chunks))
            total += len(chunks)

    if not total:
        raise ExtractionError(f"{document.path.name}: no chunkable content")

    stamp = int(time.time()) if indexed_at is None else indexed_at
    records: list[dict] = []
    index = 0
    for section, chunks in chunked:
        for chunk in chunks:
            records.append(
                {
                    "id": chunk_id(source_id_value, index),
                    "source_id": source_id_value,
                    "source_path": document.rel_path,
                    "source_name": document.path.name,
                    "source_type": document.source_type,
                    "title": document.title,
                    "author": document.author,
                    "section": section.title,
                    "page": section.page,
                    "chunk_index": index,
                    "chunk_count": total,
                    "content": chunk,
                    "content_hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:32],
                    "indexed_at": stamp,
                    "language": document.language,
                }
            )
            index += 1
    return records


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def extract_pdf(path: Path, rel_path: str) -> ExtractedDocument:
    """Extract text page by page, flagging pages that look scanned/empty."""
    warnings: list[str] = []
    sections: list[Section] = []
    total_chars = 0

    with pymupdf.open(str(path)) as pdf:
        if pdf.is_encrypted:
            raise ExtractionError(
                f"{path.name}: PDF is encrypted; remove the password before indexing"
            )
        metadata = pdf.metadata or {}
        page_count = pdf.page_count
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text()
            chars = len(text.strip())
            total_chars += chars
            if chars < MIN_PAGE_CHARS:
                warnings.append(
                    f"page {page_number} has only {chars} extractable characters "
                    "(scanned or image-only page?)"
                )
            blocks = split_layout_paragraphs(text)
            if blocks:
                sections.append(
                    Section(title=f"Page {page_number}", blocks=blocks, page=page_number)
                )

    if total_chars < MIN_DOCUMENT_CHARS:
        raise ExtractionError(
            f"{path.name}: only {total_chars} characters extracted from {page_count} "
            "page(s); this looks like a scanned PDF and needs OCR before indexing"
        )

    title = (metadata.get("title") or "").strip() or path.stem
    author = (metadata.get("author") or "").strip() or None
    return ExtractedDocument(
        path=path,
        rel_path=rel_path,
        source_type="pdf",
        title=title,
        author=author,
        sections=sections,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# EPUB
# --------------------------------------------------------------------------- #


def extract_epub(path: Path, rel_path: str) -> ExtractedDocument:
    """Extract chapters in spine (reading) order, not storage order."""
    try:
        book = epub.read_epub(str(path))
    except Exception as exc:  # ebooklib raises a variety of errors
        raise ExtractionError(f"{path.name}: cannot read EPUB: {exc}") from exc

    warnings: list[str] = []
    items = {item.get_id(): item for item in book.get_items()}

    spine_ids: list[str] = []
    for entry in book.spine:
        idref, linear = entry if isinstance(entry, tuple) else (entry, "yes")
        if str(linear).lower() == "no":
            continue
        spine_ids.append(idref)

    if spine_ids:
        ordered = [items[idref] for idref in spine_ids if idref in items]
    else:
        warnings.append("EPUB has no usable spine; falling back to item order")
        ordered = [item for item in book.get_items() if item.get_type() == ebooklib.ITEM_DOCUMENT]

    sections: list[Section] = []
    for item in ordered:
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        name = (item.get_name() or "").lower()
        if "nav" in name or "toc" in name:
            continue

        soup = BeautifulSoup(item.get_content(), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "svg", "aside"]):
            tag.decompose()

        blocks = _html_blocks(soup)
        if not blocks:
            continue

        heading = _first_heading(soup)
        fallback = Path(name).stem.replace("_", " ").strip()
        title = heading or fallback or f"Section {len(sections) + 1}"
        sections.append(Section(title=title, blocks=blocks))

    if not sections:
        raise ExtractionError(f"{path.name}: no readable content found in EPUB")

    return ExtractedDocument(
        path=path,
        rel_path=rel_path,
        source_type="epub",
        title=_dc_metadata(book, "title") or path.stem,
        author=_dc_metadata(book, "creator"),
        language=_dc_metadata(book, "language"),
        sections=sections,
        warnings=warnings,
    )


def _dc_metadata(book, name: str) -> str | None:
    values = book.get_metadata("DC", name)
    if not values:
        return None
    value = str(values[0][0]).strip()
    return value or None


def _first_heading(soup: BeautifulSoup) -> str | None:
    heading = soup.find(["h1", "h2", "h3"])
    if heading is None:
        return None
    text = heading.get_text(" ", strip=True)
    return text or None


def _html_blocks(soup: BeautifulSoup) -> list[str]:
    """Extract top-level block elements, preserving their boundaries."""
    blocks: list[str] = []
    for element in soup.find_all(_HTML_BLOCK_TAGS):
        if any(parent.name in _HTML_BLOCK_TAGS for parent in element.parents):
            continue
        if element.name == "pre":
            text = element.get_text("\n", strip=False).strip("\n")
        elif element.name == "table":
            text = _serialize_table(element)
        else:
            text = element.get_text(" ", strip=True)
        if text.strip():
            blocks.append(text.strip())

    if blocks:
        return blocks

    # Fallback for documents made only of bare text/divs.
    text = soup.get_text("\n", strip=True)
    return [line.strip() for line in text.split("\n") if line.strip()]


def _serialize_table(table) -> str:
    """Render a table as pipe-delimited rows so columns survive chunking."""
    rows: list[str] = []
    for row in table.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if rows:
        return "\n".join(rows)
    return table.get_text(" ", strip=True)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def extract_markdown(
    path: Path, rel_path: str, *, encoding: str | None = None
) -> ExtractedDocument:
    """Extract Markdown using its heading hierarchy as section boundaries."""
    text, used_encoding = read_text(path, encoding)
    warnings: list[str] = []
    if used_encoding != "utf-8-sig":
        warnings.append(f"decoded with fallback encoding '{used_encoding}'")

    tokens = _MARKDOWN.parse(text)
    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = path.stem
    current_blocks: list[str] = []
    document_title: str | None = None

    def flush() -> None:
        nonlocal current_blocks
        if current_blocks:
            sections.append(Section(title=current_title, blocks=current_blocks))
            current_blocks = []

    for position, token in enumerate(tokens):
        if token.type == "heading_open":
            level = int(token.tag[1])
            inline = tokens[position + 1] if position + 1 < len(tokens) else None
            heading = inline.content.strip() if inline else ""

            flush()
            heading_stack = [entry for entry in heading_stack if entry[0] < level]
            heading_stack.append((level, heading))
            current_title = " > ".join(title for _, title in heading_stack) or path.stem
            if level == 1 and document_title is None:
                document_title = heading

        elif token.type in ("fence", "code_block"):
            content = token.content.rstrip("\n")
            if content.strip():
                current_blocks.append(content)

        elif token.type == "inline":
            previous = tokens[position - 1].type if position else None
            if previous == "heading_open":
                continue  # already used as a section title
            content = token.content.strip()
            if content:
                current_blocks.append(content)

        elif token.type == "html_block":
            stripped = BeautifulSoup(token.content, "html.parser").get_text(" ", strip=True)
            if stripped:
                current_blocks.append(stripped)

    flush()

    if not sections:
        raise ExtractionError(f"{path.name}: no readable content")

    return ExtractedDocument(
        path=path,
        rel_path=rel_path,
        source_type="md",
        title=document_title or path.stem,
        sections=sections,
        warnings=warnings,
    )


def read_text(path: Path, encoding: str | None = None) -> tuple[str, str]:
    """Decode a text file strictly.

    UTF-8 (with optional BOM) is the default. Anything else is an error unless
    the caller explicitly names a fallback encoding, so undecodable bytes are
    never silently dropped.
    """
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError as exc:
        if encoding is None:
            raise ExtractionError(
                f"{path.name}: not valid UTF-8 ({exc}); re-save it as UTF-8 or pass --encoding"
            ) from exc
        try:
            return data.decode(encoding), encoding
        except (LookupError, UnicodeDecodeError) as fallback_exc:
            raise ExtractionError(
                f"{path.name}: cannot decode as UTF-8 ({exc}) or {encoding} ({fallback_exc})"
            ) from fallback_exc
