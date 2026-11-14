"""The only module that talks to Meilisearch.

Everything here either builds the client, declares the index schema, or waits
for an asynchronous task and turns a non-success status into an exception.
"""

from __future__ import annotations

import os
from pathlib import Path

import meilisearch
from meilisearch.errors import MeilisearchApiError, MeilisearchTimeoutError

from .config import Settings

#: What the embedding model sees. Deliberately excludes paths, ids, timestamps
#: and other indexing metadata.
DOCUMENT_TEMPLATE = "Title: {{doc.title}}\nSection: {{doc.section}}\nContent: {{doc.content}}"

SEARCHABLE_ATTRIBUTES = ["title", "section", "content"]
FILTERABLE_ATTRIBUTES = [
    "source_id",
    "source_type",
    "source_path",
    "language",
    "chunk_index",
]
DISPLAYED_ATTRIBUTES = [
    "id",
    "source_id",
    "source_path",
    "source_name",
    "source_type",
    "title",
    "author",
    "section",
    "page",
    "chunk_index",
    "chunk_count",
    "content",
]

TASK_POLL_INTERVAL_MS = 250


class TaskFailed(RuntimeError):
    """A Meilisearch task finished in a state other than ``succeeded``."""


def configure_ca_bundle(ca_bundle: Path | str | None) -> None:
    """Point ``requests`` (and therefore the SDK) at a custom CA bundle.

    The Meilisearch Python client calls module-level ``requests`` functions, so
    ``requests.Session.verify`` cannot be used to configure it. ``requests``
    honours these environment variables for every request it makes.
    """
    if not ca_bundle:
        return

    path = Path(ca_bundle).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"CA bundle not found: {path}")

    os.environ["REQUESTS_CA_BUNDLE"] = str(path)
    os.environ["CURL_CA_BUNDLE"] = str(path)


def build_client(settings: Settings) -> meilisearch.Client:
    configure_ca_bundle(settings.ca_bundle)
    return meilisearch.Client(
        settings.url,
        settings.api_key or None,
        timeout=settings.client_timeout_s,
    )


def index_exists(client: meilisearch.Client, index_name: str) -> bool:
    try:
        client.get_index(index_name)
        return True
    except MeilisearchApiError as exc:
        if getattr(exc, "code", None) == "index_not_found":
            return False
        raise


def ensure_index(
    client: meilisearch.Client, index_name: str, *, timeout_ms: int
) -> None:
    if index_exists(client, index_name):
        return
    task = client.create_index(index_name, {"primaryKey": "id"})
    wait_for_task(client, task, timeout_ms=timeout_ms, label=f"creating index '{index_name}'")


def desired_settings(settings: Settings, openai_key: str) -> dict:
    return {
        "searchableAttributes": SEARCHABLE_ATTRIBUTES,
        "filterableAttributes": FILTERABLE_ATTRIBUTES,
        "displayedAttributes": DISPLAYED_ATTRIBUTES,
        "embedders": {
            settings.embedder: {
                "source": "openAi",
                "model": settings.model,
                "apiKey": openai_key,
                "documentTemplate": DOCUMENT_TEMPLATE,
            }
        },
    }


def configure_index(
    client: meilisearch.Client,
    index_name: str,
    settings: Settings,
    openai_key: str,
) -> None:
    """Apply the index schema once and wait for the settings task to finish.

    Settings changes can trigger a full reindex, so this is an explicit
    ``init`` operation, never part of routine ingestion.
    """
    index = client.index(index_name)
    task = index.update_settings(desired_settings(settings, openai_key))
    wait_for_task(
        client,
        task,
        timeout_ms=settings.timeout_ms,
        label=f"configuring index '{index_name}'",
    )


def wait_for_task(
    client: meilisearch.Client, task_info, *, timeout_ms: int, label: str
):
    """Wait for a task and raise unless it succeeded."""
    task_uid = task_info.task_uid
    try:
        task = client.wait_for_task(
            task_uid,
            timeout_in_ms=timeout_ms,
            interval_in_ms=TASK_POLL_INTERVAL_MS,
        )
    except MeilisearchTimeoutError as exc:
        raise TaskFailed(
            f"{label}: task {task_uid} did not finish within {timeout_ms} ms; "
            "it may still complete, re-run sync later to reconcile"
        ) from exc

    if task.status != "succeeded":
        raise TaskFailed(f"{label}: task {task_uid} {_describe(task)}")
    return task


def _describe(task) -> str:
    if task.status == "failed" and task.error:
        message = task.error.get("message", "unknown error")
        code = task.error.get("code")
        return f"failed ({code}): {message}" if code else f"failed: {message}"
    return f"ended with status '{task.status}'"


def delete_stale_chunks(
    client: meilisearch.Client,
    index_name: str,
    source_id: str,
    keep_count: int,
    *,
    timeout_ms: int,
) -> None:
    """Remove chunks beyond ``keep_count`` for one source.

    Called *after* the replacement chunks have been indexed, so the document
    stays searchable throughout the update.
    """
    index = client.index(index_name)
    task = index.delete_documents(
        filter=f'source_id = "{source_id}" AND chunk_index >= {keep_count}'
    )
    wait_for_task(
        client,
        task,
        timeout_ms=timeout_ms,
        label=f"removing stale chunks for source {source_id}",
    )


def delete_source(
    client: meilisearch.Client,
    index_name: str,
    source_id: str,
    *,
    timeout_ms: int,
) -> None:
    index = client.index(index_name)
    task = index.delete_documents(filter=f'source_id = "{source_id}"')
    wait_for_task(
        client,
        task,
        timeout_ms=timeout_ms,
        label=f"deleting source {source_id}",
    )
