"""Synchronization engine: filesystem -> extraction -> chunks -> Meilisearch.

Rules enforced here:

* a source is identified by its library-relative path, so equal filenames in
  different directories never collide;
* unchanged files are not re-extracted or re-uploaded;
* replacement chunks are indexed *before* stale tail chunks are removed, so a
  document stays searchable during an update;
* a failed extraction or failed indexing task keeps the previous version and is
  retried on the next run;
* deleted files are removed from the index, but a temporarily unreadable file
  is not treated as deleted.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from . import meili
from .config import ConfigError, Settings
from .curate import CURATION_VERSION, CurationPolicy, curate_document, normalize_heading
from .extract import (
    EXTRACTION_VERSION,
    SUPPORTED_EXTENSIONS,
    ExtractedDocument,
    ExtractionError,
    build_documents,
    discover_files,
    extract,
    hash_file,
    source_id,
)
from .lock import RunLock
from .manifest import Manifest, SourceRecord

#: Manifest ``meta`` key holding the fingerprint of the last complete sync.
FINGERPRINT_META_KEY = "index_fingerprint"

#: Values that determine what the chunks look like and how they are embedded.
#: Any difference means the index no longer matches the current configuration.
FINGERPRINT_KEYS = (
    "chunk_size",
    "curation_version",
    "exclude_matter",
    "excluded_headings",
    "overlap",
    "extraction_version",
    "embedder",
    "model",
    "document_template",
    "document_template_max_bytes",
)


@dataclass
class SyncStats:
    discovered: int = 0
    new: int = 0
    modified: int = 0
    unchanged: int = 0
    deleted: int = 0
    skipped: int = 0
    failed: int = 0
    chunks_uploaded: int = 0
    chunks_removed: int = 0
    sections_excluded: int = 0
    documents_excluded: int = 0
    tasks: int = 0


@dataclass
class FilePlan:
    path: Path
    rel_path: str
    action: str  # new | modified | unchanged | retry | skipped | error
    record: SourceRecord | None
    content_hash: str | None = None
    reason: str | None = None


def batched(items, *, max_items: int, max_bytes: int | None = None):
    """Yield batches bounded by item count and (optionally) serialized size."""
    if max_items <= 0:
        raise ValueError("max_items must be positive")
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    batch: list[dict] = []
    size = 0
    for item in items:
        item_size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        if batch and (
            len(batch) >= max_items or (max_bytes is not None and size + item_size > max_bytes)
        ):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += item_size

    if batch:
        yield batch


def index_fingerprint(settings: Settings) -> dict[str, object]:
    """Return the configuration that determines the indexed chunks.

    The embedder name and model describe the embedder ``init`` configures;
    the template and byte cap are the values ``init`` would apply for this
    chunk size. Secrets are deliberately absent, so the value is safe to store.
    """
    return {
        "chunk_size": settings.chunk_size,
        "overlap": settings.overlap,
        "extraction_version": EXTRACTION_VERSION,
        "curation_version": CURATION_VERSION,
        "exclude_matter": settings.exclude_matter,
        "excluded_headings": sorted(
            filter(None, (normalize_heading(title) for title in settings.excluded_headings))
        ),
        "embedder": settings.embedder,
        "model": settings.model,
        "document_template": meili.DOCUMENT_TEMPLATE,
        "document_template_max_bytes": meili.document_template_max_bytes(settings),
    }


def fingerprint_json(fingerprint: dict[str, object]) -> str:
    """Canonical storage form: sorted keys, no optional whitespace."""
    return json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))


def curation_policy(settings: Settings) -> CurationPolicy:
    """Build the section-exclusion policy configured for this run."""
    return CurationPolicy(
        enabled=settings.exclude_matter,
        extra_titles=settings.excluded_headings,
    )


def load_fingerprint(manifest: Manifest) -> dict[str, object] | None:
    """Return the stored fingerprint, or ``None`` if absent or unreadable."""
    raw = manifest.get_meta(FINGERPRINT_META_KEY)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def fingerprint_changes(
    previous: dict[str, object] | None, current: dict[str, object]
) -> list[str]:
    """Return why the index is stale; empty means the fingerprint matches.

    Values are compared as parsed objects, not as text, so JSON formatting
    differences in an old manifest do not trigger a pointless reindex.
    """
    if previous is None:
        return ["no fingerprint recorded"]
    changes: list[str] = []
    for key in sorted(set(previous) | set(current)):
        old = previous.get(key)
        new = current.get(key)
        if old != new:
            changes.append(f"{key} {_fingerprint_value(old)} -> {_fingerprint_value(new)}")
    return changes


def _fingerprint_value(value: object) -> str:
    if value is None:
        return "unset"
    if isinstance(value, str):
        return json.dumps(value)
    return str(value)


def classify(record: SourceRecord | None, content_hash: str, *, stale: bool = False) -> str:
    if record is None:
        return "new"
    if record.content_hash != content_hash:
        return "modified"
    if record.extraction_version != EXTRACTION_VERSION:
        return "modified"
    if record.status != "indexed":
        return "retry"
    if stale:
        return "modified"
    return "unchanged"


def build_plan(
    root: Path,
    records: dict[str, SourceRecord],
    max_file_bytes: int,
    *,
    stale: bool = False,
    rehash: bool = False,
) -> tuple[list[FilePlan], list[SourceRecord]]:
    """Compare the filesystem with the manifest without changing anything.

    ``stale`` means the index fingerprint changed, so an otherwise unchanged
    file still has to be re-extracted under the new configuration. ``rehash``
    forces content hashing even when size and mtime match.
    """
    plans: list[FilePlan] = []

    for path in discover_files(root):
        rel_path = path.relative_to(root).as_posix()
        record = records.get(rel_path)

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            plans.append(
                FilePlan(
                    path,
                    rel_path,
                    "skipped",
                    record,
                    reason=f"unsupported type '{path.suffix.lower()}'",
                )
            )
            continue

        try:
            stat = path.stat()
        except OSError as exc:
            plans.append(FilePlan(path, rel_path, "error", record, reason=str(exc)))
            continue

        size = stat.st_size
        if size > max_file_bytes:
            plans.append(
                FilePlan(
                    path,
                    rel_path,
                    "skipped",
                    record,
                    reason=f"{size / (1024 * 1024):.1f} MB exceeds the size limit",
                )
            )
            continue

        needs_hash = (
            rehash
            or stale
            or record is None
            or record.size != size
            or record.mtime_ns != stat.st_mtime_ns
        )
        if needs_hash:
            try:
                content_hash = hash_file(path)
            except OSError as exc:
                plans.append(FilePlan(path, rel_path, "error", record, reason=str(exc)))
                continue
        else:
            # Size and mtime match: trust the stored hash rather than reading
            # the whole file. `--rehash` and a stale fingerprint bypass this.
            content_hash = record.content_hash

        action = classify(record, content_hash, stale=stale)
        reason = None
        if (
            stale
            and record is not None
            and action == "modified"
            and record.content_hash == content_hash
            and record.extraction_version == EXTRACTION_VERSION
            and record.status == "indexed"
        ):
            reason = "index fingerprint changed"
        plans.append(FilePlan(path, rel_path, action, record, content_hash, reason=reason))

    present = {plan.rel_path for plan in plans}
    deleted = [record for rel_path, record in records.items() if rel_path not in present]
    return plans, deleted


def run_sync(
    settings: Settings,
    root: Path,
    *,
    client,
    dry_run: bool = False,
    reindex: bool = False,
    rehash: bool = False,
) -> SyncStats:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ConfigError(f"document folder does not exist: {root}")

    manifest_path = settings.manifest_path(root)
    stats = SyncStats()

    lock = nullcontext() if dry_run else RunLock(settings.lock_path(root))
    # A dry run on a library that has never been synced should not create the
    # manifest (or its directory), so use a throwaway in-memory database.
    manifest_source = manifest_path
    if dry_run and not manifest_path.exists():
        manifest_source = Path(":memory:")

    with lock, Manifest(manifest_source) as manifest:
        stored_root = manifest.get_meta("root")
        if stored_root and stored_root != str(root):
            raise ConfigError(f"manifest {manifest_path} belongs to {stored_root}, not {root}")
        if not dry_run:
            manifest.set_meta("root", str(root))

        fingerprint = index_fingerprint(settings)
        changes = fingerprint_changes(load_fingerprint(manifest), fingerprint)
        stale = bool(changes) or reindex

        records = manifest.records()
        plans, deleted = build_plan(
            root,
            records,
            settings.max_file_bytes,
            stale=stale,
            rehash=rehash,
        )

        for plan in plans:
            if plan.action == "new":
                stats.new += 1
            elif plan.action in ("modified", "retry"):
                stats.modified += 1
            elif plan.action == "unchanged":
                stats.unchanged += 1
            else:
                stats.skipped += 1
        stats.discovered = len(plans)
        stats.deleted = len(deleted)

        _print_scan(root, stats)
        _print_fingerprint(changes, reindex=reindex, dry_run=dry_run)

        if dry_run:
            _print_dry_run(plans, deleted)
            return stats

        if not meili.index_exists(client, settings.index):
            raise ConfigError(
                f"index '{settings.index}' does not exist; run 'injest.py init' first"
            )

        print(f"\nSynchronizing Meilisearch index '{settings.index}'...")

        index = client.index(settings.index)
        for plan in plans:
            if plan.action in ("unchanged", "skipped"):
                if plan.action == "skipped" and plan.record is not None:
                    print(f"  skip {plan.rel_path}: {plan.reason}")
                continue
            _sync_one(settings, client, index, manifest, plan, stats)

        for record in deleted:
            try:
                meili.delete_source(
                    client,
                    settings.index,
                    record.source_id,
                    timeout_ms=settings.timeout_ms,
                )
                manifest.delete(record.path)
                stats.tasks += 1
                stats.chunks_removed += record.chunk_count
                print(f"  removed {record.path} ({record.chunk_count} chunks)")
            except Exception as exc:  # noqa: BLE001 - per-source isolation
                stats.failed += 1
                _error(f"removing {record.path}: {exc}")

        if stale:
            if stats.failed == 0 and not any(plan.action == "error" for plan in plans):
                manifest.set_meta(FINGERPRINT_META_KEY, fingerprint_json(fingerprint))
            else:
                _error(
                    "index fingerprint not updated because the run had failures; "
                    "the next sync will re-index every source"
                )

        _print_summary(stats)
        return stats


def _sync_one(
    settings: Settings,
    client,
    index,
    manifest: Manifest,
    plan: FilePlan,
    stats: SyncStats,
) -> None:
    old_count = plan.record.chunk_count if plan.record else 0
    try:
        document, stat = _extract_stable(plan.path, plan.rel_path, settings.encoding)
        for warning in document.warnings:
            _error(f"{plan.rel_path}: {warning}")

        curation = curate_document(document, curation_policy(settings))
        for skipped in curation.skipped:
            location = skipped.title
            if skipped.page is not None:
                location = f"{location} (page {skipped.page})"
            print(f"  excluded {plan.rel_path}: {location} — {skipped.reason}")
        stats.sections_excluded += len(curation.skipped)
        document = curation.document

        if curation.fully_excluded:
            _exclude_source(settings, client, manifest, plan, stat, old_count, stats)
            return
        if not document.sections:
            raise ExtractionError(f"{plan.rel_path}: no readable sections")

        documents = build_documents(
            document,
            chunk_size=settings.chunk_size,
            overlap=settings.overlap,
        )

        for batch in batched(
            documents, max_items=settings.batch_size, max_bytes=settings.batch_bytes
        ):
            task = index.add_documents(batch)
            meili.wait_for_task(
                client,
                task,
                timeout_ms=settings.timeout_ms,
                label=f"indexing {plan.rel_path}",
            )
            stats.tasks += 1
            stats.chunks_uploaded += len(batch)

        if old_count > len(documents):
            meili.delete_stale_chunks(
                client,
                settings.index,
                source_id(plan.rel_path),
                len(documents),
                timeout_ms=settings.timeout_ms,
            )
            stats.tasks += 1
            stats.chunks_removed += old_count - len(documents)

        manifest.record_success(
            source_id=source_id(plan.rel_path),
            path=plan.rel_path,
            content_hash=plan.content_hash or "",
            extraction_version=EXTRACTION_VERSION,
            chunk_count=len(documents),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        )
        print(f"  indexed {plan.rel_path} ({len(documents)} chunks)")

    except Exception as exc:  # noqa: BLE001 - one bad file must not abort the run
        stats.failed += 1
        manifest.record_failure(
            source_id=source_id(plan.rel_path),
            path=plan.rel_path,
            content_hash=plan.content_hash or (plan.record.content_hash if plan.record else ""),
            extraction_version=EXTRACTION_VERSION,
            error=f"{type(exc).__name__}: {exc}",
        )
        _error(f"{plan.rel_path}: {exc}")


def _exclude_source(
    settings: Settings,
    client,
    manifest: Manifest,
    plan: FilePlan,
    stat: os.stat_result,
    old_count: int,
    stats: SyncStats,
) -> None:
    """Record a source whose sections were all excluded.

    Previously indexed chunks are deleted so the source stops matching queries.
    The manifest entry is kept with a zero chunk count, which makes later syncs
    treat the file as unchanged instead of retrying it forever.
    """
    if old_count:
        meili.delete_source(
            client,
            settings.index,
            source_id(plan.rel_path),
            timeout_ms=settings.timeout_ms,
        )
        stats.tasks += 1
        stats.chunks_removed += old_count

    manifest.record_success(
        source_id=source_id(plan.rel_path),
        path=plan.rel_path,
        content_hash=plan.content_hash or "",
        extraction_version=EXTRACTION_VERSION,
        chunk_count=0,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )
    stats.documents_excluded += 1
    print(f"  excluded {plan.rel_path} entirely (no indexable sections)")


def _extract_stable(
    path: Path, rel_path: str, encoding: str | None
) -> tuple[ExtractedDocument, os.stat_result]:
    """Extract only if the file does not change while it is being read."""
    before = path.stat()
    document = extract(path, rel_path, encoding=encoding)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ExtractionError("file changed while it was being read; will retry next run")
    return document, after


def status_report(settings: Settings, root: Path) -> int:
    root = Path(root).expanduser().resolve()
    manifest_path = settings.manifest_path(root)
    if not manifest_path.exists():
        print(f"No manifest found at {manifest_path}; nothing has been indexed yet.")
        return 1

    with Manifest(manifest_path) as manifest:
        records = manifest.records()

    counts: dict[str, int] = {}
    for record in records.values():
        counts[record.status] = counts.get(record.status, 0) + 1

    print(f"Manifest: {manifest_path}")
    print(f"Sources:  {len(records):,}")
    for status in sorted(counts):
        print(f"  {status:<8} {counts[status]:>6,}")
    print(
        f"Chunks (successfully indexed): {sum(r.chunk_count for r in records.values() if r.status == 'indexed'):,}"
    )

    errors = [record for record in records.values() if record.status == "error"]
    if errors:
        print("\nSources needing attention:")
        for record in sorted(errors, key=lambda item: item.path):
            print(f"  {record.path}: {record.error}")
        return 1
    return 0


def verify(settings: Settings, root: Path, *, client) -> bool:
    root = Path(root).expanduser().resolve()
    manifest_path = settings.manifest_path(root)
    if not manifest_path.exists():
        raise ConfigError(f"no manifest found at {manifest_path}")

    with Manifest(manifest_path) as manifest:
        records = manifest.records()

    if not meili.index_exists(client, settings.index):
        _error(f"index '{settings.index}' does not exist")
        return False

    index = client.index(settings.index)
    stats = index.get_stats()
    index_settings = index.get_settings()

    indexed_chunks = sum(r.chunk_count for r in records.values() if r.status == "indexed")
    all_chunks = sum(r.chunk_count for r in records.values())
    actual = stats.number_of_documents

    embedders = index_settings.get("embedders") or {}
    embedder = embedders.get(settings.embedder)

    print(f"Index:            {settings.index}")
    print(f"Documents:        {actual:,}")
    print(f"Expected indexed: {indexed_chunks:,}")
    print(f"Expected total:   {all_chunks:,} (includes previous versions of failed sources)")

    ok = True
    if embedder is None:
        _error(f"embedder '{settings.embedder}' is not configured")
        ok = False
    else:
        print(f"Embedder:         {settings.embedder} ({embedder.get('model', 'unknown model')})")

    missing_filterable = set(meili.FILTERABLE_ATTRIBUTES) - set(
        index_settings.get("filterableAttributes") or []
    )
    if missing_filterable:
        _error(f"filterable attributes missing: {', '.join(sorted(missing_filterable))}")
        ok = False

    if actual < indexed_chunks:
        _error(
            f"index holds fewer documents ({actual:,}) than the manifest expects "
            f"({indexed_chunks:,}); re-run sync"
        )
        ok = False
    elif actual > indexed_chunks:
        print(
            "Note: the index holds more documents than the manifest expects; "
            "this is normal for failed sources (previous versions are retained) "
            "or documents indexed by an older schema. Use 'init --recreate' to rebuild."
        )

    if stats.is_indexing:
        print("Note: Meilisearch is still indexing; counts may be incomplete.")

    print("Verification passed." if ok else "Verification found problems.")
    return ok


def _print_scan(root: Path, stats: SyncStats) -> None:
    print(f"Scanning {root}...")
    print(f"  Files discovered: {stats.discovered:>6,}")
    print(f"  New:              {stats.new:>6,}")
    print(f"  Modified:         {stats.modified:>6,}")
    print(f"  Unchanged:        {stats.unchanged:>6,}")
    print(f"  Deleted:          {stats.deleted:>6,}")
    print(f"  Skipped:          {stats.skipped:>6,}")


def _print_fingerprint(changes: list[str], *, reindex: bool, dry_run: bool) -> None:
    if not changes and not reindex:
        print("Index fingerprint: unchanged")
        return
    reasons = "; ".join(changes) if changes else "forced by --reindex"
    action = "would be re-extracted" if dry_run else "will be re-extracted"
    print(f"Index fingerprint: stale; every indexed source {action} ({reasons})")


def _print_dry_run(plans: list[FilePlan], deleted: list[SourceRecord]) -> None:
    print("\nDry run: no changes were made.")
    for plan in plans:
        if plan.action in ("new", "modified", "retry"):
            detail = f" ({plan.reason})" if plan.reason else ""
            print(f"  would index [{plan.action}] {plan.rel_path}{detail}")
        elif plan.action in ("skipped", "error") and plan.record is not None:
            print(f"  would skip [{plan.action}] {plan.rel_path}: {plan.reason}")
    for record in deleted:
        print(f"  would remove {record.path} ({record.chunk_count} chunks)")


def _print_summary(stats: SyncStats) -> None:
    print(f"\n  Chunks uploaded:  {stats.chunks_uploaded:,}")
    print(f"  Chunks removed:   {stats.chunks_removed:,}")
    print(f"  Tasks succeeded:  {stats.tasks:,}")
    print(f"  Failures:         {stats.failed:,}")
    if stats.sections_excluded or stats.documents_excluded:
        print(f"  Sections excluded: {stats.sections_excluded:,}")
        print(f"  Sources excluded:  {stats.documents_excluded:,}")
    print("Sync complete." if stats.failed == 0 else "Sync finished with failures.")


def _error(message: str) -> None:
    print(f"  error: {message}", file=sys.stderr)
