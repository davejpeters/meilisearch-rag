"""Ingestion pipeline for a personal document library.

The package is deliberately small and dependency-light:

* :mod:`kb.extract` turns a file into an :class:`~kb.extract.ExtractedDocument`
  (sections made of structural blocks) without knowing anything about search.
* :mod:`kb.chunking` turns those blocks into overlapping, structure-aware chunks.
* :mod:`kb.manifest` records what has actually been indexed in SQLite.
* :mod:`kb.meili` is the only module that talks to Meilisearch.
* :mod:`kb.sync` wires the three together and owns the synchronization rules.
* :mod:`kb.eval` scores a labelled query file. It does not talk to Meilisearch
  or an LLM.

Meilisearch is one consumer of the pipeline, not part of it.
"""
