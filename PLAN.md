# Implementation plan for ROADMAP.md

Status and acceptance criteria live in [ROADMAP.md](ROADMAP.md). This file is
the short checkbox view. If the two disagree, ROADMAP.md wins.

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done

## Phase 1 — Retrieval correctness (ROADMAP Phase 1) `[x]`

`init` and `sync` have been run on the live server; evals use index `ai`.

- [x] Set `documentTemplateMaxBytes` (>= 4096) in the embedder settings so the
      whole chunk is embedded, not the first 400 bytes.
- [x] Add a minimum Meilisearch version check (1.11) for `init`.
- [x] Raise `faceting.maxValuesPerFacet` in `init` and read the nested setting
      in `ask.py` so `--source` resolution does not silently truncate at 100.
- [x] Add an opt-in integration test that applies the settings to a real server
      and asserts the server kept them.
- [x] Register the `integration` mark and drop the unused `noqa` so `ruff check`
      and default `pytest` are clean.
- [x] Document the reindex requirement and the 1.11 floor in the README.
- [x] Run `init`, then `sync`, on the live server. Do not pass the API key on
      the command line.

## Phase 2 — Retrieval evaluation harness (ROADMAP Phase 2) `[x]`

The live index is initialized and synced; commit the baseline with its cases.

- [x] Add `kb/eval.py`: JSONL cases (`query`, `expected_sources`,
      `expected_chunk_ids`, optional `source`), recall@k, MRR, nDCG@k.
- [x] Refactor retrieval so eval can score raw ranked candidates (before
      dedupe/selection) without duplicating query logic.
- [x] Add `ask.py eval --cases cases.jsonl [--k N] [--json]`.
- [x] Unit-test metrics and the CLI wiring with fakes.
- [x] Document the case format and how to record a baseline.

## Phase 3 — Chunking/config fingerprint (ROADMAP Phase 3) `[x]`

- [x] Store an index fingerprint (chunk size, overlap, extraction version,
      embedder, model, template size) in the manifest `meta` table.
- [x] Treat a fingerprint mismatch as “re-extract everything”; add
      `sync --reindex` for an explicit rebuild.
- [x] Tests: parameter change reindexes, unchanged config does not, `--reindex`
      forces it.

## Phase 4 — Packaging and CI (ROADMAP Phase 4) `[x]`

- [x] Move runtime dependencies to `[project.dependencies]`.
- [x] Add `[build-system]`, `[project.scripts]` (`kb-ingest`, `kb-ask`), and a
      dev dependency group (including Hypothesis).
- [x] Align `requires-python` and the README on 3.12+.
- [x] Remove duplicated `requirements*.txt`; document `uv sync --locked`.
- [x] Add `[tool.ruff]` (line length 100) and run `ruff format`.
- [x] Add `.github/workflows/ci.yml`: `uv sync --locked`, lint, format check,
      tests on 3.12/3.13.

## Phase 5 — CLI dispatch (ROADMAP Phase 5) `[x]`

- [x] `ask.py`: only the first token decides whether `ask` is implied; added a
      test for `ask.py what is search`.
- [x] `injest.py`: insert `sync` when options precede the folder, using option
      arity derived from the parser, so `--url X sync DIR` still works.
- [x] Tests for both dispatch helpers, including the ambiguous
      `--url sync DIR` case.

## Phase 6 — Correctness, security and performance `[x]`

- [x] Cap `_merge_tiny_tail` so chunks never exceed `chunk_size`; add
      Hypothesis property tests.
- [x] `load_secret`: whitespace-only env var falls through to `pass`.
- [x] Warn when `--api-key` is used (shell history/process list exposure).
- [x] Report encrypted PDFs as encrypted, not as scanned.
- [x] Escape passage/passages delimiters in prompt content.
- [x] Capture `finish_reason` and `usage`; warn on truncation; support
      `max_completion_tokens`.
- [x] Store size/mtime in the manifest and hash only when they change; add
      `sync --rehash`.
- [x] Stream directory discovery instead of sorting the whole tree.
- [x] Add `--source-type` and `--language` filters to `ask`/`search`.
- [x] Add `--snippets` (`_formatted` crop/highlight) to `search`.
- [x] Preserve table/code fidelity: EPUB tables as rows, PDF layout where
      possible, and no prose normalization inside preformatted blocks.
- [x] Fix the vacuous chunking assertion; add `generate_answer` success test.

## Phase 7 — Ingestion-time curation `[x]`

- [x] Add `kb/curate.py` with exact front/back-matter heading matching and
      opt-out/custom-heading policy.
- [x] Detect index/TOC PDF pages by first-line heading or dotted leaders.
- [x] Apply before chunking, log skipped sections, and handle fully excluded
      sources (zero chunks, previous chunks removed).
- [x] Add `--keep-front-matter` and `--exclude-heading` to `sync`.
- [x] Include `CURATION_VERSION` and curation settings in the fingerprint.
- [x] Unit tests for matching, opt-out, full exclusion, cleanup, and
      fingerprint fields.

## Phase 8 — Verification

- [ ] `uv lock`, `uv sync --locked`.
- [ ] `ruff check`, `ruff format --check`, full pytest suite.
- [ ] Final README pass and summary.

## Deferred (with rationale)

- MMR/reranking: the roadmap says “consider once the eval harness exists”.
  The harness lands in Phase 2, but a meaningful reranker needs a labelled
  baseline from the real library. Documented as the next step after recording
  one.
- OCR, local embedders, tagging, file watching: explicitly out of scope in the
  README.
- External vector store: Meilisearch already stores the chunk vectors and runs
  hybrid search behind `kb/meili.py`. A second store adds a parallel sync path
  for no measured gain; revisit only for a concrete scale/latency/model
  limitation.
