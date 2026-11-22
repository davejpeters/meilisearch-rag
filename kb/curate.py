"""Ingestion-time exclusion of front/back matter.

Back-of-book indexes, tables of contents, bibliographies, copyright pages and
similar navigation matter are keyword-dense but rarely answer a question. They
match many queries, crowd real evidence out of the candidate pool, and cost
embedding calls.

Curation happens after extraction and before chunking. Nothing is removed from
the source file, so the decision is reversible and the exact sections that were
dropped are reported by ``sync``.

Matching is deliberately conservative:

* a heading must match a known label exactly (case and punctuation are ignored,
  and a leading chapter/part number is stripped), so ``Index`` is excluded while
  ``Indexing`` and ``Index of Terms`` are kept;
* a Markdown heading hierarchy such as ``Book > Index`` matches on any part;
* a PDF page is excluded when its first line is a known heading, or when it
  looks like an index/TOC page (many dotted leaders with page numbers).

Bump :data:`CURATION_VERSION` whenever the rules change; it is part of the sync
fingerprint, so existing sources are re-extracted on the next sync.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .extract import ExtractedDocument, Section

#: Bump when curation output changes. The sync fingerprint includes this value.
CURATION_VERSION = 1

#: Labels that are almost always navigation or attribution matter rather than
#: content that answers a question. Values are normalized at import time.
_DEFAULT_LABELS = (
    "index",
    "name index",
    "subject index",
    "author index",
    "general index",
    "index of names",
    "index of subjects",
    "index of authors",
    "contents",
    "table of contents",
    "contents at a glance",
    "brief contents",
    "detailed contents",
    "list of figures",
    "list of tables",
    "list of illustrations",
    "list of abbreviations",
    "bibliography",
    "references",
    "works cited",
    "literature cited",
    "about the author",
    "about the authors",
    "about the contributors",
    "notes on contributors",
    "copyright",
    "acknowledgements",
    "acknowledgments",
    "also by",
    "also by the author",
)

_HEADING_HIERARCHY = re.compile(r"\s*>\s*")
_CHAPTER_PREFIX = re.compile(
    r"^(?:(?:chapter|part|appendix|section)\s+)?(?:[0-9]+|[ivxlcdm]+)\b[\s.:;\-\u2013\u2014]*"
)
_DOTTED_LEADER = re.compile(r"\.{3,}\s*\d+\s*$")

#: Minimum lines before a PDF page can be judged index-like, and the fraction
#: of lines that must carry a dotted leader and page number.
_MIN_INDEX_LINES = 8
_INDEX_LINE_RATIO = 0.35


def normalize_heading(text: str) -> str:
    """Reduce a heading to lowercase words, dropping chapter/part numbering."""
    text = text.casefold().replace("&", " and ")
    words = "".join(character if character.isalnum() else " " for character in text)
    text = " ".join(words.split())
    if not text:
        return ""
    return _CHAPTER_PREFIX.sub("", text).strip()


DEFAULT_EXCLUDED_TITLES = frozenset(normalize_heading(label) for label in _DEFAULT_LABELS)


@dataclass(frozen=True)
class SkippedSection:
    """One section or PDF page that curation removed."""

    title: str
    page: int | None
    reason: str


@dataclass(frozen=True)
class CurationPolicy:
    """Which headings to exclude, or whether to curate at all."""

    enabled: bool = True
    extra_titles: tuple[str, ...] = ()

    def excluded_titles(self) -> frozenset[str]:
        extra = frozenset(
            normalized
            for normalized in (normalize_heading(title) for title in self.extra_titles)
            if normalized
        )
        return DEFAULT_EXCLUDED_TITLES | extra

    def reason_for(self, section: Section) -> str | None:
        """Return why ``section`` should be skipped, or ``None`` to keep it."""
        if not self.enabled:
            return None

        titles = self.excluded_titles()
        if section.page is not None:
            for heading in _first_lines(section, limit=3):
                if _matches_heading(heading, titles):
                    return f"front/back matter heading '{heading}'"
            return _index_page_signal(section)

        if _matches_heading(section.title, titles):
            return f"front/back matter heading '{section.title}'"
        return None


@dataclass(frozen=True)
class CurationResult:
    """A curated document plus a record of what was dropped."""

    document: ExtractedDocument
    skipped: tuple[SkippedSection, ...]

    @property
    def fully_excluded(self) -> bool:
        return bool(self.skipped) and not self.document.sections


def curate_document(
    document: ExtractedDocument,
    policy: CurationPolicy | None = None,
) -> CurationResult:
    """Drop front/back matter sections from ``document``.

    The input is not mutated. A document whose sections are all excluded comes
    back with an empty ``sections`` list; the caller decides how to record it.
    """
    policy = policy or CurationPolicy()
    if not policy.enabled:
        return CurationResult(document=document, skipped=())

    kept: list[Section] = []
    skipped: list[SkippedSection] = []
    for section in document.sections:
        reason = policy.reason_for(section)
        if reason is None:
            kept.append(section)
        else:
            skipped.append(SkippedSection(section.title, section.page, reason))

    if not skipped:
        return CurationResult(document=document, skipped=())

    return CurationResult(
        document=replace(document, sections=kept),
        skipped=tuple(skipped),
    )


def _matches_heading(title: str, excluded: frozenset[str]) -> bool:
    """Match a heading, including any part of a ``A > B`` hierarchy."""
    parts = [part for part in _HEADING_HIERARCHY.split(title) if part.strip()]
    return any(normalize_heading(part) in excluded for part in (parts or [title]))


def _first_lines(section: Section, *, limit: int) -> list[str]:
    """Return up to ``limit`` leading non-empty lines from a section."""
    lines: list[str] = []
    for block in section.blocks:
        for line in block.splitlines():
            stripped = line.strip()
            if stripped:
                lines.append(stripped)
                if len(lines) >= limit:
                    return lines
    return lines


def _index_page_signal(section: Section) -> str | None:
    """Detect an index/TOC-style PDF page from dotted leaders."""
    lines = [
        line.strip() for block in section.blocks for line in block.splitlines() if line.strip()
    ]
    if len(lines) < _MIN_INDEX_LINES:
        return None

    leaders = sum(1 for line in lines if _DOTTED_LEADER.search(line))
    if leaders >= _MIN_INDEX_LINES and leaders / len(lines) >= _INDEX_LINE_RATIO:
        return (
            f"index-style page ({leaders} of {len(lines)} lines have "
            "dotted leaders and page numbers)"
        )
    return None
