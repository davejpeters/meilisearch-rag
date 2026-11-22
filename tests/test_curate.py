"""Ingestion-time exclusion of front/back matter."""

from __future__ import annotations

from pathlib import Path

from kb.curate import (
    CurationPolicy,
    curate_document,
    normalize_heading,
)
from kb.extract import ExtractedDocument, Section


def make_document(sections: list[Section], *, source_type: str = "md") -> ExtractedDocument:
    return ExtractedDocument(
        path=Path("book.md"),
        rel_path="book.md",
        source_type=source_type,
        title="Book",
        sections=sections,
    )


def test_normalize_heading_ignores_case_punctuation_and_numbering():
    assert normalize_heading("Index") == "index"
    assert normalize_heading("Table of Contents!") == "table of contents"
    assert normalize_heading("Chapter 12: Index") == "index"
    assert normalize_heading("Part III — References") == "references"
    assert normalize_heading("Índice") == "índice"
    assert normalize_heading("Indexing") == "indexing"


def test_default_titles_are_matched_exactly():
    policy = CurationPolicy()

    assert policy.reason_for(Section("Index", ["A 1, B 2"]))
    assert policy.reason_for(Section("Subject Index", ["A 1"]))
    assert policy.reason_for(Section("Contents", ["Chapter 1"]))
    assert policy.reason_for(Section("List of Figures", ["Figure 1"]))
    assert policy.reason_for(Section("Book > Index", ["A 1"]))
    assert policy.reason_for(Section("Chapter 12: Index", ["A 1"]))
    assert policy.reason_for(Section("Part III: References", ["A 1"]))

    assert policy.reason_for(Section("Indexing", ["Postgres indexes"])) is None
    assert policy.reason_for(Section("Index of Terms", ["A 1"])) is None
    assert policy.reason_for(Section("References and Further Reading", ["A 1"])) is None


def test_extra_titles_are_normalized_and_opt_in():
    policy = CurationPolicy(extra_titles=("Colophon",))

    assert policy.reason_for(Section("Colophon", ["Printed in…"]))
    assert CurationPolicy().reason_for(Section("Colophon", ["Printed in…"])) is None


def test_disabled_policy_keeps_everything():
    document = make_document([Section("Index", ["A 1"]), Section("Body", ["Useful"])])

    result = curate_document(document, CurationPolicy(enabled=False))

    assert result.document is document
    assert result.skipped == ()
    assert not result.fully_excluded


def test_curate_document_removes_only_excluded_sections_and_does_not_mutate():
    document = make_document(
        [
            Section("Intro", ["Useful text."]),
            Section("Index", ["Alpha 1, Beta 2"]),
            Section("Body", ["More useful text."]),
        ]
    )

    result = curate_document(document)

    assert [section.title for section in result.document.sections] == ["Intro", "Body"]
    assert [section.title for section in document.sections] == ["Intro", "Index", "Body"]
    assert [item.title for item in result.skipped] == ["Index"]
    assert "heading 'Index'" in result.skipped[0].reason
    assert not result.fully_excluded


def test_all_sections_excluded_marks_document_fully_excluded():
    document = make_document([Section("Index", ["Alpha 1"])])

    result = curate_document(document)

    assert result.document.sections == []
    assert result.fully_excluded


def test_pdf_page_with_front_matter_heading_is_excluded():
    policy = CurationPolicy()
    section = Section(
        "Page 241",
        ["A Book Title", "Index", "Alpha 1, Beta 2"],
        page=241,
    )

    reason = policy.reason_for(section)

    assert reason is not None
    assert "heading 'Index'" in reason


def test_pdf_page_with_dotted_leaders_is_excluded():
    policy = CurationPolicy()
    lines = [
        f"Topic {letter} ......... {number}" for letter, number in zip("abcdefghij", range(10))
    ]
    section = Section("Page 240", ["\n".join(lines)], page=240)

    reason = policy.reason_for(section)

    assert reason is not None
    assert "index-style page" in reason


def test_pdf_prose_page_with_short_lines_is_kept():
    policy = CurationPolicy()
    lines = [f"Line {number} of ordinary prose continues here." for number in range(10)]
    section = Section("Page 12", ["\n".join(lines)], page=12)

    assert policy.reason_for(section) is None
