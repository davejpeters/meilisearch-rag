"""The only module that talks to Meilisearch.

Everything here either builds the client, declares the index schema, or waits
for an asynchronous task and turns a non-success status into an exception.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import meilisearch
from meilisearch.errors import MeilisearchApiError, MeilisearchTimeoutError

from .config import ConfigError, Settings

#: What the embedding model sees. Deliberately excludes paths, ids, timestamps
#: and other indexing metadata.
DOCUMENT_TEMPLATE = "Title: {{doc.title}}\nSection: {{doc.section}}\nContent: {{doc.content}}"

#: Meilisearch truncates the rendered document template to 400 bytes by
#: default, which is shorter than a single chunk. Keep the whole chunk plus
#: title/section in the embedded text.
DOCUMENT_TEMPLATE_MAX_BYTES = 4096

#: The default facet cap is 100, which silently truncates source lists used by
#: ``ask.py --source`` and ``ask.py sources``.
MAX_VALUES_PER_FACET = 1000

#: ``documentTemplateMaxBytes`` was added in Meilisearch v1.11.
MIN_SERVER_VERSION = (1, 11)

_VERSION_PATTERN = re.compile(r"(\d+)\.(\d+)")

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


#: Extracted system trust stores, in the order they are checked. ``requests``
#: defaults to certifi, which does *not* include locally installed roots
#: (Caddy, mkcert, an internal CA), so a homelab server fails verification
#: unless one of these is used.
SYSTEM_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",  # Debian, Ubuntu, Arch
    "/etc/pki/tls/certs/ca-bundle.crt",  # RHEL, CentOS, Fedora
    "/etc/ssl/ca-bundle.pem",  # openSUSE
    "/etc/ssl/cert.pem",  # macOS, Alpine
)


def default_ca_bundle() -> Path | None:
    """Return the first readable system trust store, if one exists."""
    for candidate in SYSTEM_CA_BUNDLES:
        path = Path(candidate)
        if path.is_file() and os.access(path, os.R_OK):
            return path
    return None


def _validate_ca_bundle(path: Path) -> None:
    if not path.is_file():
        raise ConfigError(f"CA bundle not found: {path}")
    if os.access(path, os.R_OK):
        return

    system = default_ca_bundle()
    hint = (
        f"Use the extracted system bundle instead: {system}"
        if system
        else "Copy the certificate somewhere this user can read."
    )
    mode = oct(path.stat().st_mode & 0o777)
    raise ConfigError(
        f"CA bundle is not readable by this user: {path} (mode {mode}). {hint}"
    )


def configure_ca_bundle(ca_bundle: Path | str | None) -> None:
    """Point ``requests`` (and therefore the SDK) at a CA bundle.

    The Meilisearch Python client calls module-level ``requests`` functions, so
    ``requests.Session.verify`` cannot be used to configure it. ``requests``
    honours these environment variables for every request it makes.

    Without an explicit bundle, an existing environment override is validated
    and otherwise the operating system trust store is used. That makes locally
    installed roots (the usual reason verification fails in a homelab) work
    without any flags.
    """
    if ca_bundle is None:
        ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get(
            "CURL_CA_BUNDLE"
        )
    if ca_bundle is None:
        ca_bundle = default_ca_bundle()
    if ca_bundle is None:
        return

    path = Path(ca_bundle).expanduser()
    _validate_ca_bundle(path)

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


def ensure_server_version(
    client: meilisearch.Client, *, minimum: tuple[int, int] = MIN_SERVER_VERSION
) -> None:
    """Fail early when the server cannot honour the index schema.

    ``documentTemplateMaxBytes`` is silently ignored (or rejected) by older
    servers, so a mismatch would quietly degrade embeddings.
    """
    get_version = getattr(client, "get_version", None)
    if get_version is None:  # test doubles and very old SDKs
        return

    try:
        payload = get_version()
    except Exception as exc:  # SDK and HTTP errors vary by server version
        raise ConfigError(f"could not determine the Meilisearch version: {exc}") from exc

    raw = str((payload or {}).get("pkgVersion") or "")
    match = _VERSION_PATTERN.match(raw)
    if match is None:
        return

    version = (int(match.group(1)), int(match.group(2)))
    if version < minimum:
        raise ConfigError(
            f"Meilisearch {minimum[0]}.{minimum[1]} or newer is required "
            f"(server reports {raw}); older versions do not support "
            "documentTemplateMaxBytes"
        )


def document_template_max_bytes(settings: Settings) -> int:
    """Bytes of rendered template to embed: the whole chunk plus metadata."""
    return max(DOCUMENT_TEMPLATE_MAX_BYTES, settings.chunk_size + 1024)


def desired_settings(settings: Settings, openai_key: str) -> dict:
    return {
        "searchableAttributes": SEARCHABLE_ATTRIBUTES,
        "filterableAttributes": FILTERABLE_ATTRIBUTES,
        "displayedAttributes": DISPLAYED_ATTRIBUTES,
        "faceting": {"maxValuesPerFacet": MAX_VALUES_PER_FACET},
        "embedders": {
            settings.embedder: {
                "source": "openAi",
                "model": settings.model,
                "apiKey": openai_key,
                "documentTemplate": DOCUMENT_TEMPLATE,
                "documentTemplateMaxBytes": document_template_max_bytes(settings),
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
