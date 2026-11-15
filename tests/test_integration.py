"""Opt-in checks against a real Meilisearch server.

Run with:

    MEILI_INTEGRATION_URL=https://search.example \
    MEILI_INTEGRATION_KEY=... \
    pytest -m integration

The default suite skips these tests. They exist to catch server-side defaults
that in-memory fakes cannot model, such as ``documentTemplateMaxBytes``.
"""

from __future__ import annotations

import os
import uuid

import pytest

from kb import meili
from kb.config import Settings

URL = os.environ.get("MEILI_INTEGRATION_URL")
KEY = os.environ.get("MEILI_INTEGRATION_KEY")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not URL, reason="set MEILI_INTEGRATION_URL to run"),
]


def test_server_accepts_embedding_and_facet_settings():
    settings = Settings(url=URL, api_key=KEY or None, timeout_s=30)
    client = meili.build_client(settings)
    index_name = f"kb_integration_{uuid.uuid4().hex[:8]}"

    task = client.create_index(index_name, {"primaryKey": "id"})
    meili.wait_for_task(client, task, timeout_ms=settings.timeout_ms, label="create")

    payload = {
        "faceting": {"maxValuesPerFacet": meili.MAX_VALUES_PER_FACET},
        "embedders": {
            "integration": {
                "source": "userProvided",
                "dimensions": 3,
                "documentTemplate": meili.DOCUMENT_TEMPLATE,
                "documentTemplateMaxBytes": meili.DOCUMENT_TEMPLATE_MAX_BYTES,
            }
        },
    }

    try:
        index = client.index(index_name)
        task = index.update_settings(payload)
        meili.wait_for_task(client, task, timeout_ms=settings.timeout_ms, label="settings")

        applied = index.get_settings()
        assert (
            applied["embedders"]["integration"]["documentTemplateMaxBytes"]
            == meili.DOCUMENT_TEMPLATE_MAX_BYTES
        )
        assert (
            applied["faceting"]["maxValuesPerFacet"] == meili.MAX_VALUES_PER_FACET
        )
    finally:
        task = client.delete_index(index_name)
        meili.wait_for_task(client, task, timeout_ms=settings.timeout_ms, label="delete")
