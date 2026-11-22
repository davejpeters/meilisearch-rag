from __future__ import annotations

import json
import os
import sqlite3

import pytest

import kb.sync as sync_module
from kb.config import Settings
from kb.extract import source_id
from kb.manifest import Manifest
from kb.sync import (
    FINGERPRINT_KEYS,
    FINGERPRINT_META_KEY,
    batched,
    fingerprint_changes,
    run_sync,
    verify,
)
from tests.conftest import FakeClient


@pytest.fixture
def client() -> FakeClient:
    fake = FakeClient()
    fake.create_index("kb", {"primaryKey": "id"})
    return fake


def make_settings(tmp_path, **overrides) -> Settings:
    values = {
        "api_key": "test-key",
        "index": "kb",
        "manifest": tmp_path / "manifest.sqlite",
        "chunk_size": 120,
        "overlap": 20,
        "batch_size": 2,
        "batch_bytes": 10_000,
        "timeout_s": 5,
    }
    values.update(overrides)
    return Settings(**values)


def write_markdown(path, paragraphs: int = 10, title: str = "Doc") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(
        f"Paragraph {index}. This sentence explains something useful. "
        "Another sentence adds detail to the paragraph."
        for index in range(paragraphs)
    )
    path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    return root


def test_initial_sync_indexes_document(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path)

    stats = run_sync(make_settings(tmp_path), library, client=client)

    documents = client.source_documents("a.md")
    assert stats.new == 1
    assert stats.failed == 0
    assert documents
    assert stats.chunks_uploaded == len(documents)
    assert all(document["chunk_count"] == len(documents) for document in documents)
    assert [document["chunk_index"] for document in documents] == list(range(len(documents)))


def test_second_sync_does_nothing_for_unchanged_files(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)

    wait_calls = client.wait_calls
    stats = run_sync(settings, library, client=client)

    assert stats.unchanged == 1
    assert stats.chunks_uploaded == 0
    assert client.wait_calls == wait_calls


def test_manifest_records_size_and_mtime(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path)
    settings = make_settings(tmp_path)

    run_sync(settings, library, client=client)

    stat = path.stat()
    with Manifest(settings.manifest) as manifest:
        record = manifest.get("a.md")
    assert record.size == stat.st_size
    assert record.mtime_ns == stat.st_mtime_ns


def test_unchanged_file_is_not_hashed_again(library, tmp_path, client, monkeypatch):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    calls = []
    real_hash_file = sync_module.hash_file

    def counting_hash(path):
        calls.append(path)
        return real_hash_file(path)

    monkeypatch.setattr(sync_module, "hash_file", counting_hash)
    run_sync(settings, library, client=client)
    assert len(calls) == 1

    calls.clear()
    stats = run_sync(settings, library, client=client)

    assert stats.unchanged == 1
    assert calls == []


def test_same_size_and_mtime_change_needs_rehash(library, tmp_path, client):
    path = library / "a.md"
    path.write_text("# Doc\n\nAAAA\n", encoding="utf-8")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    stat = path.stat()

    path.write_text("# Doc\n\nBBBB\n", encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    stats = run_sync(settings, library, client=client)
    assert stats.unchanged == 1
    assert "BBBB" not in client.source_documents("a.md")[0]["content"]

    stats = run_sync(settings, library, client=client, rehash=True)
    assert stats.modified == 1
    assert "BBBB" in client.source_documents("a.md")[0]["content"]


def test_old_manifest_is_migrated_with_size_and_mtime_columns(tmp_path):
    path = tmp_path / "manifest.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE sources (
            source_id TEXT PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            content_hash TEXT NOT NULL,
            extraction_version INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            last_indexed_at TEXT,
            status TEXT NOT NULL,
            error TEXT
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO sources VALUES ('abc', 'a.md', 'hash', 1, 2, NULL, 'indexed', NULL);
        """
    )
    connection.commit()
    connection.close()

    with Manifest(path) as manifest:
        record = manifest.get("a.md")

    assert record.size is None
    assert record.mtime_ns is None
    assert record.content_hash == "hash"


def test_shortened_document_removes_stale_tail(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path, paragraphs=12)
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    old_count = len(client.source_documents("a.md"))
    assert old_count > 3

    write_markdown(path, paragraphs=1)
    stats = run_sync(settings, library, client=client)

    documents = client.source_documents("a.md")
    assert len(documents) < old_count
    assert stats.chunks_removed == old_count - len(documents)
    assert max(document["chunk_index"] for document in documents) == len(documents) - 1


def test_deleted_file_is_removed_from_index(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path)
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    assert client.source_documents("a.md")

    path.unlink()
    stats = run_sync(settings, library, client=client)

    assert stats.deleted == 1
    assert client.source_documents("a.md") == []
    with Manifest(settings.manifest) as manifest:
        assert manifest.get("a.md") is None


def test_extraction_failure_keeps_previous_version(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path)
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    previous = client.source_documents("a.md")

    path.write_bytes(b"# Broken \xff\xfe\n")
    stats = run_sync(settings, library, client=client)

    assert stats.failed == 1
    assert client.source_documents("a.md") == previous
    with Manifest(settings.manifest) as manifest:
        record = manifest.get("a.md")
    assert record.status == "error"
    assert record.chunk_count == len(previous)


def test_failed_task_keeps_old_chunks_and_retries(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path, paragraphs=6)
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    previous = client.source_documents("a.md")

    write_markdown(path, paragraphs=2)
    client.fail_tasks = True
    stats = run_sync(settings, library, client=client)

    assert stats.failed == 1
    assert client.source_documents("a.md") == previous
    with Manifest(settings.manifest) as manifest:
        assert manifest.get("a.md").status == "error"

    client.fail_tasks = False
    stats = run_sync(settings, library, client=client)

    assert stats.failed == 0
    assert stats.modified == 1
    with Manifest(settings.manifest) as manifest:
        assert manifest.get("a.md").status == "indexed"


def test_equal_filenames_in_different_directories_do_not_collide(library, tmp_path, client):
    write_markdown(library / "Python" / "introduction.md", paragraphs=2, title="Python Intro")
    write_markdown(library / "Go" / "introduction.md", paragraphs=2, title="Go Intro")
    settings = make_settings(tmp_path)

    run_sync(settings, library, client=client)

    python_docs = client.source_documents("Python/introduction.md")
    go_docs = client.source_documents("Go/introduction.md")
    assert python_docs and go_docs
    assert {document["id"] for document in python_docs}.isdisjoint(
        {document["id"] for document in go_docs}
    )
    assert python_docs[0]["source_id"] == source_id("Python/introduction.md")


def test_dry_run_makes_no_changes(library, tmp_path, client):
    path = library / "a.md"
    write_markdown(path)
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)

    write_markdown(path, paragraphs=2)
    before = dict(client.documents)
    wait_calls = client.wait_calls
    stats = run_sync(settings, library, client=client, dry_run=True)

    assert stats.modified == 1
    assert client.documents == before
    assert client.wait_calls == wait_calls


def test_dry_run_on_new_library_creates_no_manifest(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)

    stats = run_sync(settings, library, client=None, dry_run=True)

    assert stats.new == 1
    assert not settings.manifest.exists()


def test_verify_passes_after_sync(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)

    assert verify(settings, library, client=client) is True


def test_batched_respects_item_and_byte_limits():
    items = [{"id": str(index), "content": "x" * 40} for index in range(10)]

    by_count = list(batched(items, max_items=3))
    assert [len(batch) for batch in by_count] == [3, 3, 3, 1]

    by_bytes = list(batched(items, max_items=100, max_bytes=200))
    assert sum(len(batch) for batch in by_bytes) == 10
    assert all(len(batch) < 100 for batch in by_bytes)
    assert len(by_bytes) > 1


def test_batched_rejects_invalid_limits():
    with pytest.raises(ValueError):
        list(batched([], max_items=0))
    with pytest.raises(ValueError):
        list(batched([], max_items=1, max_bytes=0))


def read_fingerprint(settings: Settings) -> dict | None:
    with Manifest(settings.manifest) as manifest:
        raw = manifest.get_meta(FINGERPRINT_META_KEY)
    return json.loads(raw) if raw is not None else None


def test_sync_records_a_canonical_fingerprint(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)

    run_sync(settings, library, client=client)

    with Manifest(settings.manifest) as manifest:
        raw = manifest.get_meta(FINGERPRINT_META_KEY)
    assert raw is not None
    fingerprint = json.loads(raw)
    assert list(fingerprint) == sorted(FINGERPRINT_KEYS)
    assert fingerprint["chunk_size"] == 120
    assert fingerprint["overlap"] == 20
    assert fingerprint["extraction_version"] >= 1
    assert fingerprint["document_template_max_bytes"] >= 4096
    assert "api_key" not in fingerprint
    assert "test-key" not in raw


def test_chunk_size_change_reindexes_unchanged_files(library, tmp_path, client):
    write_markdown(library / "a.md", paragraphs=20)
    run_sync(make_settings(tmp_path), library, client=client)
    before = [document["content"] for document in client.source_documents("a.md")]

    stats = run_sync(make_settings(tmp_path, chunk_size=400), library, client=client)

    after = [document["content"] for document in client.source_documents("a.md")]
    assert stats.modified == 1
    assert stats.unchanged == 0
    assert stats.chunks_uploaded == len(after)
    assert after != before


def test_fingerprint_is_compared_as_parsed_json_not_text(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    with Manifest(settings.manifest) as manifest:
        fingerprint = json.loads(manifest.get_meta(FINGERPRINT_META_KEY))
        manifest.set_meta(FINGERPRINT_META_KEY, json.dumps(fingerprint, indent=2))

    stats = run_sync(settings, library, client=client)

    assert stats.unchanged == 1
    assert stats.chunks_uploaded == 0


def test_missing_fingerprint_reindexes_even_when_content_is_unchanged(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    with Manifest(settings.manifest) as manifest:
        manifest.connection.execute("DELETE FROM meta WHERE key = ?", (FINGERPRINT_META_KEY,))
        manifest.connection.commit()

    stats = run_sync(settings, library, client=client)

    assert stats.modified == 1
    assert stats.unchanged == 0
    assert read_fingerprint(settings) is not None


def test_failed_run_keeps_the_old_fingerprint(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)

    write_markdown(library / "a.md", paragraphs=3)
    client.fail_tasks = True
    stale_settings = make_settings(tmp_path, chunk_size=200)
    stats = run_sync(stale_settings, library, client=client)

    assert stats.failed == 1
    assert read_fingerprint(settings)["chunk_size"] == 120

    client.fail_tasks = False
    stats = run_sync(stale_settings, library, client=client)

    assert stats.failed == 0
    assert stats.modified == 1
    assert read_fingerprint(settings)["chunk_size"] == 200


def test_reindex_forces_a_reupload_without_content_changes(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    wait_calls = client.wait_calls

    stats = run_sync(settings, library, client=client, reindex=True)

    assert stats.modified == 1
    assert stats.unchanged == 0
    assert stats.chunks_uploaded > 0
    assert client.wait_calls > wait_calls


def test_dry_run_reports_fingerprint_change_and_writes_nothing(library, tmp_path, client, capsys):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    before = read_fingerprint(settings)
    wait_calls = client.wait_calls

    stats = run_sync(
        make_settings(tmp_path, chunk_size=200),
        library,
        client=client,
        dry_run=True,
    )

    output = capsys.readouterr().out
    assert stats.modified == 1
    assert "chunk_size 120 -> 200" in output
    assert "would be re-extracted" in output
    assert read_fingerprint(settings) == before
    assert client.wait_calls == wait_calls


def test_fingerprint_changes_reports_each_difference():
    current = {"chunk_size": 200, "overlap": 20, "extraction_version": 1}

    assert fingerprint_changes(None, current) == ["no fingerprint recorded"]
    assert fingerprint_changes(dict(current), current) == []
    previous = dict(current, chunk_size=150, overlap=10)
    assert fingerprint_changes(previous, current) == [
        "chunk_size 150 -> 200",
        "overlap 10 -> 20",
    ]


# --------------------------------------------------------------------------- #
# Ingestion-time curation
# --------------------------------------------------------------------------- #


def test_sync_excludes_front_and_back_matter(library, tmp_path, client):
    path = library / "book.md"
    path.write_text(
        "# Book\n\n"
        "## Intro\n\n"
        + "Useful sentence explains something. " * 8
        + "\n\n## Index\n\nAlpha 1, Beta 2.\n",
        encoding="utf-8",
    )

    stats = run_sync(make_settings(tmp_path), library, client=client)

    documents = client.source_documents("book.md")
    assert stats.sections_excluded == 1
    assert stats.documents_excluded == 0
    assert documents
    assert {document["section"] for document in documents} == {"Book > Intro"}
    assert all("Alpha 1" not in document["content"] for document in documents)


def test_fully_excluded_document_is_recorded_with_zero_chunks(library, tmp_path, client):
    path = library / "book.md"
    path.write_text("# Index\n\nAlpha 1, Beta 2.\n", encoding="utf-8")
    settings = make_settings(tmp_path)

    stats = run_sync(settings, library, client=client)

    assert stats.documents_excluded == 1
    assert stats.sections_excluded == 1
    assert client.source_documents("book.md") == []
    with Manifest(settings.manifest) as manifest:
        record = manifest.get("book.md")
    assert record.status == "indexed"
    assert record.chunk_count == 0

    wait_calls = client.wait_calls
    stats = run_sync(settings, library, client=client)

    assert stats.unchanged == 1
    assert stats.documents_excluded == 0
    assert client.wait_calls == wait_calls


def test_keep_front_matter_disables_exclusion(library, tmp_path, client):
    path = library / "book.md"
    path.write_text("# Index\n\nAlpha 1, Beta 2.\n", encoding="utf-8")

    stats = run_sync(
        make_settings(tmp_path, exclude_matter=False),
        library,
        client=client,
    )

    assert stats.sections_excluded == 0
    assert stats.documents_excluded == 0
    assert client.source_documents("book.md")


def test_enabling_curation_removes_previous_chunks(library, tmp_path, client):
    path = library / "book.md"
    path.write_text("# Index\n\nAlpha 1, Beta 2.\n", encoding="utf-8")
    run_sync(make_settings(tmp_path, exclude_matter=False), library, client=client)
    previous = client.source_documents("book.md")
    assert previous

    stats = run_sync(make_settings(tmp_path), library, client=client)

    assert stats.modified == 1
    assert stats.documents_excluded == 1
    assert stats.chunks_removed == len(previous)
    assert client.source_documents("book.md") == []


def test_extra_excluded_heading_is_applied(library, tmp_path, client):
    path = library / "book.md"
    path.write_text(
        "# Book\n\n"
        "## Body\n\n"
        + "Useful sentence explains something. " * 8
        + "\n\n## Colophon\n\nPrinted by Example Press.\n",
        encoding="utf-8",
    )

    stats = run_sync(
        make_settings(tmp_path, excluded_headings=("Colophon",)),
        library,
        client=client,
    )

    documents = client.source_documents("book.md")
    assert stats.sections_excluded == 1
    assert {document["section"] for document in documents} == {"Book > Body"}
    assert all("Printed by" not in document["content"] for document in documents)


def test_fingerprint_records_curation_settings(library, tmp_path, client):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path, excluded_headings=("Colophon",))

    run_sync(settings, library, client=client)

    fingerprint = read_fingerprint(settings)
    assert fingerprint["curation_version"] >= 1
    assert fingerprint["exclude_matter"] is True
    assert fingerprint["excluded_headings"] == ["colophon"]
