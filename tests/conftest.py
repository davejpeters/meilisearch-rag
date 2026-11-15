"""Test doubles for the Meilisearch client.

The fake applies tasks synchronously and supports the two delete filters the
pipeline emits, so synchronization behaviour can be tested without a server.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

from meilisearch.errors import MeilisearchApiError, MeilisearchError

from kb.meili import FILTERABLE_ATTRIBUTES

_FILTER_PATTERN = re.compile(
    r'source_id = "([0-9a-f]+)"(?: AND chunk_index >= (\d+))?'
)


class FakeApiError(MeilisearchApiError):
    def __init__(self, message: str, code: str | None = None) -> None:
        MeilisearchError.__init__(self, message)
        self.status_code = 404
        self.code = code
        self.link = None
        self.type = None


class FakeClient:
    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}
        self.indexes: dict[str, dict] = {}
        self._queue: dict[int, tuple[str, object]] = {}
        self._next_uid = 0

        self.fail_tasks = False
        self.raise_on_add: Exception | None = None
        self.applied: list[tuple[str, int]] = []
        self.wait_calls = 0

    # -- client API ------------------------------------------------------- #

    def index(self, name: str) -> FakeIndex:
        return FakeIndex(self, name)

    def get_index(self, name: str) -> FakeIndex:
        if name not in self.indexes:
            raise FakeApiError(f"Index `{name}` not found.", code="index_not_found")
        return FakeIndex(self, name)

    def get_version(self):
        return {"pkgVersion": "1.11.0"}

    def create_index(self, name: str, options: dict | None = None):
        if name in self.indexes:
            raise FakeApiError("index already exists", code="index_already_exists")
        self.indexes[name] = {"primaryKey": (options or {}).get("primaryKey")}
        return self._enqueue("noop", None)

    def delete_index(self, name: str):
        self.indexes.pop(name, None)
        self.documents.clear()
        return self._enqueue("noop", None)

    def wait_for_task(self, uid: int, timeout_in_ms: int = 5000, interval_in_ms: int = 50):
        operation, payload = self._queue.pop(uid)
        self.wait_calls += 1

        if self.fail_tasks:
            return SimpleNamespace(
                uid=uid,
                status="failed",
                error={"message": "simulated failure", "code": "internal"},
            )

        if operation == "add":
            for document in payload:
                self.documents[document["id"]] = document
            self.applied.append(("add", len(payload)))
        elif operation == "delete":
            matching = [
                key
                for key, document in self.documents.items()
                if _matches(document, payload)
            ]
            for key in matching:
                del self.documents[key]
            self.applied.append(("delete", len(matching)))

        return SimpleNamespace(uid=uid, status="succeeded", error=None)

    # -- helpers ---------------------------------------------------------- #

    def _enqueue(self, operation: str, payload):
        self._next_uid += 1
        self._queue[self._next_uid] = (operation, payload)
        return SimpleNamespace(task_uid=self._next_uid)

    def source_documents(self, source_path: str) -> list[dict]:
        return sorted(
            (
                document
                for document in self.documents.values()
                if document["source_path"] == source_path
            ),
            key=lambda document: document["chunk_index"],
        )


class FakeIndex:
    def __init__(self, client: FakeClient, name: str) -> None:
        self.client = client
        self.name = name

    def add_documents(self, documents, primary_key: str | None = None):
        if self.client.raise_on_add is not None:
            raise self.client.raise_on_add
        self.client.indexes.setdefault(self.name, {})
        return self.client._enqueue("add", list(documents))

    def delete_documents(self, ids=None, *, filter: str | None = None):
        return self.client._enqueue("delete", filter)

    def get_stats(self):
        return SimpleNamespace(
            number_of_documents=len(self.client.documents), is_indexing=False
        )

    def get_settings(self):
        return {
            "embedders": {"openai": {"model": "text-embedding-3-small"}},
            "filterableAttributes": list(FILTERABLE_ATTRIBUTES),
            "faceting": {"maxValuesPerFacet": 1000},
        }

    def search(self, query: str, opt_params: dict | None = None):
        return {"hits": [], "facetDistribution": {}}


def _matches(document: dict, filter_expression: str) -> bool:
    match = _FILTER_PATTERN.fullmatch(filter_expression)
    if match is None:  # pragma: no cover - guards against filter drift
        raise AssertionError(f"unexpected filter: {filter_expression}")
    source_id, minimum = match.groups()
    if document["source_id"] != source_id:
        return False
    return minimum is None or document["chunk_index"] >= int(minimum)
