from __future__ import annotations

import json

import pytest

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

    stats = run_sync(
        make_settings(tmp_path, chunk_size=400), library, client=client
    )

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
        manifest.set_meta(
            FINGERPRINT_META_KEY, json.dumps(fingerprint, indent=2)
        )

    stats = run_sync(settings, library, client=client)

    assert stats.unchanged == 1
    assert stats.chunks_uploaded == 0


def test_missing_fingerprint_reindexes_even_when_content_is_unchanged(
    library, tmp_path, client
):
    write_markdown(library / "a.md")
    settings = make_settings(tmp_path)
    run_sync(settings, library, client=client)
    with Manifest(settings.manifest) as manifest:
        manifest.connection.execute(
            "DELETE FROM meta WHERE key = ?", (FINGERPRINT_META_KEY,)
        )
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


def test_dry_run_reports_fingerprint_change_and_writes_nothing(
    library, tmp_path, client, capsys
):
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
