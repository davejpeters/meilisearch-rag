from __future__ import annotations

import pymupdf
import pytest
from bs4 import BeautifulSoup
from ebooklib import epub

from kb.extract import (
    ExtractionError,
    _html_blocks,
    build_documents,
    discover_files,
    extract_epub,
    extract_markdown,
    extract_pdf,
    source_id,
)

# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def test_markdown_preserves_heading_hierarchy(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text(
        "# Python\n\n"
        "## Concurrency\n\n"
        "### Event Loops\n\n"
        "The event loop schedules tasks.\n\n"
        "### Coroutines\n\n"
        "Coroutines suspend and resume.\n",
        encoding="utf-8",
    )

    document = extract_markdown(path, "notes.md")

    assert document.title == "Python"
    assert [section.title for section in document.sections] == [
        "Python > Concurrency > Event Loops",
        "Python > Concurrency > Coroutines",
    ]
    assert document.sections[0].blocks == ["The event loop schedules tasks."]


def test_markdown_keeps_code_fences_intact(tmp_path):
    path = tmp_path / "code.md"
    path.write_text(
        "# Code\n\n```python\ndef connect():\n\n    return create_connection()\n```\n",
        encoding="utf-8",
    )

    document = extract_markdown(path, "code.md")

    assert document.sections[0].blocks == ["def connect():\n\n    return create_connection()"]


def test_markdown_code_indentation_survives_chunking(tmp_path):
    path = tmp_path / "code.md"
    path.write_text(
        "# Code\n\n```python\ndef connect():\n    return create_connection()\n```\n",
        encoding="utf-8",
    )

    document = extract_markdown(path, "code.md")
    records = build_documents(document, chunk_size=500, overlap=0)

    assert "    return create_connection()" in records[0]["content"]


def test_markdown_pipe_table_stays_one_block(tmp_path):
    path = tmp_path / "table.md"
    path.write_text(
        "# Table\n\n"
        "| Name | Type | Default |\n"
        "| --- | --- | --- |\n"
        "| ratio | float | 0.5 |\n"
        "| k | int | 20 |\n",
        encoding="utf-8",
    )

    document = extract_markdown(path, "table.md")

    assert document.sections[0].blocks == [
        "| Name | Type | Default |\n| --- | --- | --- |\n| ratio | float | 0.5 |\n| k | int | 20 |"
    ]


def test_markdown_rejects_invalid_utf8_by_default(tmp_path):
    path = tmp_path / "latin.md"
    path.write_bytes(b"# Caf\xe9\n\nInvalid byte.\n")

    with pytest.raises(ExtractionError, match="not valid UTF-8"):
        extract_markdown(path, "latin.md")


def test_markdown_accepts_explicit_fallback_encoding(tmp_path):
    path = tmp_path / "latin.md"
    path.write_bytes(b"# Caf\xe9\n\nBody.\n")

    document = extract_markdown(path, "latin.md", encoding="latin-1")

    assert document.title == "Café"
    assert any("fallback encoding" in warning for warning in document.warnings)


def test_markdown_without_content_fails(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("   \n\n", encoding="utf-8")

    with pytest.raises(ExtractionError, match="no readable content"):
        extract_markdown(path, "empty.md")


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def test_pdf_extracts_pages_and_metadata(tmp_path):
    path = tmp_path / "paper.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "First page content. " * 10)
    pdf.set_metadata({"title": "A Paper", "author": "A. Author"})
    pdf.save(str(path))
    pdf.close()

    document = extract_pdf(path, "paper.pdf")

    assert document.title == "A Paper"
    assert document.author == "A. Author"
    assert [section.page for section in document.sections] == [1]
    assert "First page content." in document.sections[0].blocks[0]


def test_pdf_without_text_reports_ocr_requirement(tmp_path):
    path = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(str(path))
    pdf.close()

    with pytest.raises(ExtractionError, match="scanned PDF"):
        extract_pdf(path, "scanned.pdf")


def test_pdf_layout_is_not_collapsed(tmp_path):
    path = tmp_path / "layout.pdf"
    lines = [
        "Name        Value       Notes",
        "ratio       0.5         semantic weight",
        "k           20          candidates",
        "    return create_connection()",
        "This prose line makes the page long enough to be trusted.",
    ]
    pdf = pymupdf.open()
    page = pdf.new_page()
    for index, line in enumerate(lines):
        page.insert_text((72, 72 + index * 16), line, fontname="cour", fontsize=11)
    pdf.save(str(path))
    pdf.close()

    document = extract_pdf(path, "layout.pdf")
    text = "\n".join(block for section in document.sections for block in section.blocks)

    assert "Name        Value" in text
    assert "    return create_connection()" in text


def test_encrypted_pdf_is_reported_as_encrypted(tmp_path):
    path = tmp_path / "secret.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Secret content. " * 10)
    pdf.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="password",
        owner_pw="password",
    )
    pdf.close()

    with pytest.raises(ExtractionError, match="encrypted"):
        extract_pdf(path, "secret.pdf")


# --------------------------------------------------------------------------- #
# EPUB
# --------------------------------------------------------------------------- #


def _write_epub(path, chapters, spine_order):
    book = epub.EpubBook()
    book.set_identifier("test-book")
    book.set_title("Test Book")
    book.set_language("en")
    book.add_author("Test Author")

    items = {}
    for file_name, title, body in chapters:
        chapter = epub.EpubHtml(title=title, file_name=file_name, lang="en")
        chapter.content = (
            f"<html><head><title>{file_name}</title></head>"
            f"<body><h1>{title}</h1><p>{body}</p></body></html>"
        )
        book.add_item(chapter)
        items[file_name] = chapter

    book.toc = tuple(items[file_name] for file_name in spine_order)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = [items[file_name] for file_name in spine_order]
    epub.write_epub(str(path), book)


def test_epub_follows_spine_order_not_storage_order(tmp_path):
    path = tmp_path / "book.epub"
    _write_epub(
        path,
        chapters=[
            ("z_stored_first.xhtml", "Chapter One", "First chapter text."),
            ("a_stored_second.xhtml", "Chapter Two", "Second chapter text."),
        ],
        spine_order=["a_stored_second.xhtml", "z_stored_first.xhtml"],
    )

    document = extract_epub(path, "book.epub")

    assert [section.title for section in document.sections] == [
        "Chapter Two",
        "Chapter One",
    ]
    assert document.title == "Test Book"
    assert document.author == "Test Author"
    assert document.language == "en"


def test_epub_uses_heading_not_html_title(tmp_path):
    path = tmp_path / "heading.epub"
    _write_epub(
        path,
        chapters=[("chapter_04.xhtml", "The Real Title", "Body text.")],
        spine_order=["chapter_04.xhtml"],
    )

    document = extract_epub(path, "heading.epub")

    assert document.sections[0].title == "The Real Title"


def test_epub_table_is_serialized_as_rows():
    html = "<table><tr><th>Name</th><th>Value</th></tr><tr><td>ratio</td><td>0.5</td></tr></table>"

    assert _html_blocks(BeautifulSoup(html, "html.parser")) == ["| Name | Value |\n| ratio | 0.5 |"]


def test_broken_epub_raises_extraction_error(tmp_path):
    path = tmp_path / "broken.epub"
    path.write_bytes(b"not a zip file")

    with pytest.raises(ExtractionError, match="cannot read EPUB"):
        extract_epub(path, "broken.epub")


# --------------------------------------------------------------------------- #
# Identity and records
# --------------------------------------------------------------------------- #


def test_source_ids_differ_for_equal_filenames_in_different_directories():
    assert source_id("Python/introduction.md") != source_id("Go/introduction.md")


def test_discover_files_streams_stable_supported_paths_and_skips_hidden(tmp_path):
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.pdf").write_bytes(b"%PDF")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "c.md").write_text("# C\n", encoding="utf-8")
    (tmp_path / ".dot.md").write_text("# Dot\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "a.md")

    found = [path.relative_to(tmp_path).as_posix() for path in discover_files(tmp_path)]

    assert found == ["a.md", "sub/b.pdf"]


def test_chunk_ids_are_unique_per_source(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text(
        "# Doc\n\n" + "\n\n".join(f"Paragraph {i}." for i in range(20)), encoding="utf-8"
    )
    document = extract_markdown(path, "Python/doc.md")

    records = build_documents(document, chunk_size=80, overlap=10)
    ids = [record["id"] for record in records]

    assert len(ids) == len(set(ids))
    assert all(record["source_id"] == source_id("Python/doc.md") for record in records)
    assert all(record["chunk_count"] == len(records) for record in records)
    assert [record["chunk_index"] for record in records] == list(range(len(records)))
