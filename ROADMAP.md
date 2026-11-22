# Roadmap

Living plan for retrieval quality, reproducibility, and a feedback loop.
Status lives here. `PLAN.md` is the short checkbox view of the same phases;
if the two disagree, this file wins.

Status: `[ ]` not started · `[~]` in progress · `[x]` done

Last updated: 2026-11-22.

## Baseline

Reviewed against the working tree on 2026-11-15.

- Suite: **131 passed, 1 deselected** (`uv run pytest -q`). The deselected
  test is the opt-in Meilisearch integration check. `pytest -m integration`
  selects it and skips it unless `MEILI_INTEGRATION_URL` is set. No
  unknown-mark warning.
- `ruff check` is clean.
- `ruff format --check` is clean (`[tool.ruff]` sets `line-length = 100`;
  the one-time reformat landed in Phase 4).
- Architecture is unchanged and worth keeping: `extract → chunk → manifest →
  Meili`, with per-file failure isolation. Meilisearch stays behind `kb/meili.py`.
- `format_passages` is committed (`cc890a8`, `89297a8`). The review's "commit
  that first" step is done.

## Already decided

- OCR, local embedders, tagging, and file watching stay out. The README says
  so, and nothing below depends on them.
- Reranking waits until Phase 2 has a labelled baseline from the real library.
  A reranker with no eval set is a guess.
- Python version is **3.12+**, matching `pyproject.toml`. The README's "3.11+"
  is the thing to fix, not the project metadata.
- The chunk budget should be a hard ceiling. `_merge_tiny_tail` may not emit a
  chunk larger than `chunk_size`. A soft budget makes the embedder cap and the
  token budget lie.
- Eval scores the **raw ranked hits**, before dedupe and the token budget.
  Selection is a separate number, reported beside retrieval, not mixed into it.

## Order

Each phase is independently shippable. Do not start a later phase to "finish"
an earlier one.

1. Close Phase 1 and reindex. Everything semantic is wrong until this lands
   on the server, not just in `desired_settings()`.
2. Phase 2, then record a baseline on the real library. Later retrieval
   changes are not "improvements" without that number.
3. Phase 3. Chunk-size experiments are silent no-ops until the fingerprint
   exists, so do this before tuning `--chunk-size`.
4. Phase 4. Packaging and CI. Do this before the diff gets larger; format
   noise will otherwise bury every review.
5. Phase 5. Small, and it unblocks the legacy invocations the README already
   documents.
6. Phase 6. Correctness nits. Pull any item forward if it blocks a phase
   above; do not do the whole list as one change.

---

## Phase 1 — Retrieval settings the server actually applies `[x]`

Code is closed, and `init`/`sync` have been run on the live server. The eval
index is `ai`.

The embedder was only seeing the first 400 bytes of a template whose content
is up to ~1,500 characters. `init` also never raised `maxValuesPerFacet`
(default 100), so `--source` resolution goes unreliable past 100 distinct
paths. Fakes cannot catch either default.

### Landed

- `[x]` `documentTemplateMaxBytes` is set in `desired_settings()`
      (`kb/meili.py`). Floor is 4,096; it grows with `chunk_size + 1024`.
- `[x]` `ensure_server_version()` rejects servers older than 1.11, where that
      option did not exist. `init` calls it.
- `[x]` `faceting.maxValuesPerFacet` is set to 1,000. `list_sources()` reads
      the nested setting and still warns when the returned list hits the cap.
- `[x]` Opt-in integration test applies those settings to a real server and
      reads them back (`tests/test_integration.py`).
- `[x]` Unit coverage for the settings payload and the version check.
- `[x]` `integration` mark is registered. Default `pytest` deselects it via
      `addopts`; `pytest -m integration` still selects it.
- `[x]` Unused `noqa: BLE001` removed. `ruff check` is clean.
- `[x]` README names the 1.11 floor, the reindex cost, and the 1,000 facet cap.

### Operator step — done

`init` and `sync` have been run on the live server. `init` is the only command
that writes settings. Changing `documentTemplateMaxBytes` makes Meilisearch
regenerate embeddings; that can take a while and costs embedding-provider
calls. `sync` does not apply settings. Do not put the API key on the command
line.

```sh
./injest.py init
./injest.py sync ~/Knowledge
```

### Done when

- `[x]` Default `pytest` is green with no unknown-mark warning.
- `[x]` `ruff check` is clean.
- `[x]` README names the 1.11 floor and the reindex.
- `[x]` `init` has been run on the real server.

### Out of scope

Paginating `get_documents` for libraries past 1,000 sources. Revisit only if
`sources` warns on a real library. Do not build it speculatively.

---

## Phase 2 — Retrieval eval harness `[x]`

The harness is in. `init` and `sync` have run on the live server, so evals now
measure the configured embedder; the eval index is `ai`. A baseline is only
meaningful with the labelled cases and configuration that produced it, so
commit `eval/baseline.json` and the case file together.

Recorded baseline (`eval/baseline.json`, 3 cases, k=20, semantic ratio 0.5):
retrieval recall@20 **0.833**, MRR **0.690**, nDCG@20 **0.722**; selected
**0.667** across all three. Re-record it after changing the case file, chunking,
or embedder configuration.

`search --json` was the seed. Without recall@k, MRR, and nDCG, changes to
`--semantic-ratio`, `--threshold`, `--chunk-size`, and any future reranker
are not measurable. The harness does not call an LLM.

### Shape

- New module `kb/eval.py`. `ask.py` only parses args and prints. Metrics do
  not import Meilisearch.
- Case file is JSONL. One object per line:

  ```json
  {"query": "…", "expected_sources": ["books/Clean Code.epub"], "expected_chunk_ids": ["abc-00007"], "source": "optional filter"}
  ```

  `query` is required. A case must set `expected_sources`,
  `expected_chunk_ids`, or both. `source` is the same filter `ask` already
  resolves. Unknown keys are an error, not ignored.
- Relevance is binary. A source hit is a candidate whose `source_path`
  equals an expected path, or whose path endswith the expected suffix if the
  label has no slash. A chunk hit is an exact `id`. Document that rule next
  to the case format so labels are written the same way every time.
- Score **two** lists, separately:
  1. Raw hits, in server order, after the ranking-score floor, **before**
     `select_passages`. This is the retrieval number.
  2. Selected passages. This shows what dedupe and the token budget threw
     away. It is not the number used to tune the embedder.
- Metrics, all pure functions of `(ranked_ids, relevant_ids, k)`:
  - recall@k — fraction of relevant ids present in the top k
  - MRR — `1 / rank` of the first relevant hit, else 0
  - nDCG@k — binary gains, log2 discount, normalized by the ideal ranking
- `retrieve()` must expose the pre-selection candidate list. Do not duplicate
  `build_search_params` inside the eval command. A flag or a small result
  field is enough; do not add a second search path.
- CLI: `ask.py eval --cases cases.jsonl [--k N] [--json]`, plus the existing
  search flags (`--semantic-ratio`, `--threshold`, `--candidate-k`,
  `--source` as a default the case can override). `--json` prints per-case
  and aggregate scores. Non-zero exit if the file is empty or a case is
  malformed. A low score is not an error; this is a measuring tool.
- Tests use the existing fakes. No network. Cover: perfect ranking, relevant
  hit at rank 2, no hit, source-suffix match, chunk-id match, malformed
  line, empty file.
- A committed `eval/cases.jsonl` can start with two or three hand-written
  cases so the command is exercisable. The **baseline** (`eval/baseline.json`)
  is recorded by running against the real index after Phase 1's reindex, and
  is not generated in CI.

### Done when

- `[x]` `ask.py eval --cases … --json` prints recall@k, MRR, and nDCG@k for
      raw hits and for selected passages, with no OpenAI call.
- `[x]` Unit tests cover the metric edge cases above.
- `[x]` README replaces "future retrieval-evaluation harness" with the case
      format and the command that records a baseline.
- `[x]` README gives the case format and the command that records a baseline,
      and says the number must come from the real library. No invented numbers.

### Depends on

Phase 1 applied on the server, if the baseline is meant to mean anything.
Phase 1 is now applied; the baseline uses the `ai` index.

---

## Phase 3 — Index fingerprint `[x]`

`classify()` (`kb/sync.py`) compared only content hash, `EXTRACTION_VERSION`,
and status. Changing `--chunk-size`, `--overlap`, the embedder, or the model
left every unchanged file `unchanged`, so the index kept the old chunks.

`Manifest.get_meta` / `set_meta` already exist. Use them. Do not add a column.

### Landed

- `[x]` `index_fingerprint()` builds the object from `Settings` and
      `meili.DOCUMENT_TEMPLATE`; one meta key, `index_fingerprint`, canonical
      JSON with sorted keys and no secrets.
- `[x]` `fingerprint_changes()` compares parsed objects and reports
      `key old -> new`. A missing or unreadable fingerprint is a mismatch.
      The dry run prints the reason.
- `[x]` `classify(..., stale=True)` marks otherwise unchanged files
      `modified`; content-only changes keep the existing behaviour.
- `[x]` The new fingerprint is written only after a run with zero failures and
      no planning errors. A failed run leaves the old value, so the next run
      still reindexes.
- `[x]` `sync --reindex` forces the same path when the fingerprint matches.
      `--dry-run` writes no meta.
- `[x]` Tests cover unchanged config, a chunk-size change, parsed-JSON
      comparison, a missing fingerprint, a failed run, `--reindex`, and
      dry-run output. 131 passed, 1 deselected; `ruff check` clean.
- `[x]` README documents the fingerprint, the reindex cost, and `--reindex`.

### Shape

- One meta key, `index_fingerprint`. Value is a canonical JSON object with
  sorted keys: `chunk_size`, `overlap`, `extraction_version`, `embedder`,
  `model`, `document_template`, `document_template_max_bytes`. No secrets.
- Compare fingerprints as parsed objects, not as strings someone might
  pretty-print differently.
- Mismatch means every currently indexed file is planned as `modified`.
  Say why in the dry-run output (`chunk_size 1500 -> 2000`).
- Write the new fingerprint only after the run finishes with zero failures.
  A crash mid-run must leave the old fingerprint in place so the next run
  still knows the index is stale. A partial upload is already retried by
  status; do not invent a second recovery path.
- First run against a manifest that has no fingerprint: treat it as a
  mismatch and re-extract. Silent adoption would freeze whatever chunking
  happens to be in the index.
- `sync --reindex` forces the same path even when the fingerprint matches.
- `--dry-run` reports the mismatch and does not write meta.

### Done when

- `[x]` Tests: unchanged config does not re-extract; a chunk-size change does;
      a failed run does not store the new fingerprint; `--reindex` forces it;
      dry-run writes nothing.
- `[x]` README says parameter changes reindex, and names `--reindex`.

### Depends on

Phase 1's template byte cap, so the fingerprint includes the value the
server will actually use. Can otherwise land in parallel with Phase 2.

---

## Phase 4 — Packaging, format, CI `[x]`

Runtime deps lived in `[dependency-groups].dev`. There was no `[build-system]`
or `[project.scripts]`, so `uv sync --no-dev` installed a project with no
dependencies. `requirements.txt` duplicated `pyproject.toml`, the README install
path bypassed `uv.lock`, and `uv.lock` itself was ignored by `*.lock`.

### Landed

- `[x]` Runtime dependencies moved to `[project.dependencies]` with the
      existing pins. `hypothesis` added to the dev group.
- `[x]` Hatchling build backend. Wheel includes `kb/`, `ask.py`, and
      `injest.py`; `kb-ingest` and `kb-ask` are installed entry points.
- `[x]` `requires-python = ">=3.12"`; README install is `uv sync --locked`.
- `[x]` `requirements.txt` and `requirements-dev.txt` deleted with the README
      update.
- `[x]` `[tool.ruff]` sets `line-length = 100`; the one-time `ruff format`
      landed here. `ruff format --check` is clean.
- `[x]` `.gitignore` no longer hides `uv.lock` (`!uv.lock`), so the lock is
      part of the change.
- `[x]` `.github/workflows/ci.yml` runs `uv sync --locked`, `ruff check`,
      `ruff format --check`, and `pytest` on 3.12 and 3.13. No secrets; the
      integration mark stays deselected.
- `[x]` Verified `uv sync --locked --no-dev` imports `kb` and the entry points
      run; built a wheel and checked its contents. 131 passed, 1 deselected.

### Shape

- `[project.dependencies]`: the current runtime set (`meilisearch`,
  `pymupdf`, `ebooklib`, `beautifulsoup4`, `markdown-it-py`, `openai`).
  Keep the existing pins.
- `[dependency-groups].dev`: `pytest`, `ruff`, and `hypothesis` (Phase 6
  uses it; adding it here avoids a second packaging change).
- `[build-system]` with hatchling. `[project.scripts]`: `kb-ingest` and
  `kb-ask`. Keep `injest.py` / `ask.py` as the documented wrappers. The
  filename typo is not worth a break in this phase.
- `requires-python = ">=3.12"`. README says 3.12+, and the install block
  becomes `uv sync --locked`.
- Delete `requirements.txt` and `requirements-dev.txt` in the same change
  as the README update. A leftover file will be used.
- `[tool.ruff]` with `line-length = 100` and a short `exclude` if needed.
  Then run `ruff format` once, in this phase, so later diffs are not
  formatting.
- `.github/workflows/ci.yml`: `uv sync --locked`, `ruff check`,
  `ruff format --check`, `pytest` on 3.12 and 3.13. Do not run the
  integration mark. No secrets in the workflow.

### Done when

- `[x]` `uv sync --locked` and `uv sync --locked --no-dev` both produce an
      environment that imports `kb`.
- `[x]` `uv lock` is updated; add the now-trackable `uv.lock` to the commit.
- `[x]` CI config exists and the three local commands it runs are green.
- `[x]` README no longer mentions `requirements*.txt` or Python 3.11.

### Depends on

Nothing. Do it before Phase 5 and 6 so those diffs are not mixed with a
reformat.

---

## Phase 5 — CLI dispatch `[x]`

`ask.py` used to prepend `ask` only when **no** argument was a subcommand
name, so `./ask.py what is search` failed with `invalid choice: 'what'`.
`injest.py` inserted `sync` only when `argv[0]` was not a flag, so
`./injest.py --dry-run ~/Knowledge` failed while `./injest.py ~/Knowledge`
worked.

### Landed

- `[x]` `ask.py`: `_normalise_argv` looks only at the first token. It
      rewrites `--list-sources` to `sources`, leaves a leading subcommand or
      `-h`/`--help` alone, and otherwise prepends `ask`. The
      `any(arg in SUBCOMMANDS)` scan is gone.
- `[x]` `injest.py`: `_command_names`, `_option_arities`, and
      `_find_command` derive the behaviour from the parser instead of a
      hand-maintained flag list. `_normalise_argv` prepends `sync` when no
      command token is present and moves a command found after its options
      to the front, so `--url X sync DIR` parses as sync.
- `[x]` Tests cover both helpers, `./ask.py what is search`,
      `./injest.py --dry-run <folder>`, `--url X sync DIR`, and the
      ambiguous `--url sync DIR`, where `sync` is the option value.
- `[x]` `injest.py -h` and `--help` still show the top-level parser.

### Done when

- `[x]` `ask.main(["what", "is", "search"])` reaches the `ask` handler.
- `[x]` `injest.main(["--dry-run", folder])` exits 0 without a manifest.
- `[x]` A subcommand in position 0 is never rewritten.

---

## Phase 6 — Correctness, security, performance `[x]`

Independent items. One commit each. None of them change the retrieval
number except the filters, which should be measured with Phase 2 if they
land after it.

### Chunk budget `[x]`

`_merge_tiny_tail` can exceed `chunk_size`
(`chunk_blocks(["A"*740, "B"*740, "C"*100], 1500, 200)` → one 1,584-character
chunk). If the merge would exceed `chunk_size`, leave the tail alone.
Property test (Hypothesis): every emitted chunk has length ≤ `chunk_size`,
overlap < `chunk_size`, and concatenating chunks with overlap removed
covers the input blocks. Fix `test_does_not_split_words`: the
`or chunk.strip()` disjunct is always true.

Landed: `_merge_tiny_tail` leaves the tail separate when merging would
exceed `chunk_size`. Hypothesis properties cover the budget and
overlap-free coverage, and `test_does_not_split_words` no longer has the
always-true `or chunk.strip()` disjunct.

### Secrets and errors `[x]`

- `load_secret`: a whitespace-only env var falls through to `pass`. Today
  `"   "` is returned stripped as `""` only when the value is falsy after
  strip — actually `if value:` treats `"   "` as present and returns `""`
  after strip, which skips `pass`. Fall through when the stripped value is
  empty.
- `--api-key` stays (scripts need it) but warns on stderr that the value
  is visible in shell history and the process list. Do not accept a new
  way to pass the key.
- Encrypted PDFs: `page.get_text()` on an encrypted document is not "a
  scanned PDF". Detect encryption (PyMuPDF exposes this) and raise
  `ExtractionError` that says the file is encrypted. Add a fixture or a
  stub; do not commit a real encrypted document unless it is tiny and
  generated in the test.

Landed: `load_secret` strips the env value and treats an empty result as
missing, so `"   "` falls through to `pass`. `meili_api_key` and
`openai_api_key` warn on stderr when a CLI value is used. Encrypted PDFs
raise an `ExtractionError` that names encryption before any text
extraction; the test generates a tiny encrypted PDF at runtime.

### Extraction fidelity `[x]`

- EPUB tables are flattened into one block per cell: `_HTML_BLOCK_TAGS`
  includes `td`/`th` but not `table`/`tr`, so row and column boundaries are
  lost. Serialize each row with delimiters and keep the table as one block.
- PDF tables and aligned code are flattened by `page.get_text()`; the
  blank-line splitter and whitespace normalization then destroy columns and
  indentation. Compare `find_tables()` or a layout-preserving mode against the
  eval set before choosing.
- Markdown fenced code already survives (`kb/extract.py` appends the fence
  content as one block). Markdown tables survive only because the CommonMark
  preset leaves GFM table syntax as paragraph text with pipes; if GFM tables
  are enabled, serialize rows instead of letting each inline token become a
  block.
- `normalize_text` collapses runs of horizontal whitespace in PDF prose. Do
  not apply it to blocks known to be code or tables.

Landed: `EXTRACTION_VERSION` is 2, so the next sync re-extracts every
source. EPUB tables become pipe-delimited rows in one block, Markdown code
and pipe tables have regression tests, and PDF extraction uses
`split_layout_paragraphs`, which preserves horizontal spacing instead of
running `normalize_text` over code and aligned text.

### Prompt and generation `[x]`

- `build_messages` inserts passage text raw inside `<passage>`. A document
  containing `</passage>` breaks out of the wrapper. Escape the closing
  tag, or wrap with a per-request nonce boundary and escape that nonce if
  it appears in the content. The system prompt must name the same boundary.
  Test with a passage that contains the delimiter.
- `generate_answer` ignores `finish_reason` and `usage`. A `length` finish
  is a truncated answer and must warn. Include prompt and completion
  tokens in `--json` and `--debug`. Send `max_completion_tokens` when the
  model needs it, and keep `max_tokens` for models that still use it — do
  not send both blindly; check the SDK's current parameter and document
  the choice in the function. Add a success-path test; only the failure
  path is covered today.

Landed: prompt boundaries carry a per-request nonce
(`<passages-…>` / `<passage-… id="S1">`), and a nonce that appears in
content is defused with a zero-width character. `Answer` records
`finish_reason` and token usage; `finish_reason=length` warns about
truncation. The token limit is `max_completion_tokens` for o-series and
GPT-5 models and `max_tokens` otherwise, never both.

### Sync cost `[x]`

- Manifest stores `size` and `mtime_ns`. Hash a file only when either
  differs from the stored value, or when `--rehash` is set. A fingerprint
  mismatch (Phase 3) still re-extracts; the mtime shortcut must not hide
  that.
- `discover_files` streams the walk. Sorting the whole tree is only
  required for stable output; sort the relative paths after the walk if a
  test depends on order, but do not materialize `rglob` into a list first
  if the tree is large. Measure before adding a clever cache.

Landed: the manifest stores nullable `size` and `mtime_ns` (migrated with
`ALTER TABLE`), an unchanged size and mtime reuse the stored hash, and
`sync --rehash` forces hashing. `discover_files` streams `os.walk`, sorts
one directory at a time, and skips hidden paths and symlinks.

### Retrieval UX `[x]`

- `--source-type` and `--language` on `ask` and `search`. Both fields are
  already filterable. Reject unknown values the same way `--source` rejects
  an unknown path.
- `search --snippets` prints `_formatted` crop/highlight when the server
  returns it, and falls back to the current full-text view when it does not.

Landed: `--source-type` and `--language` work on `ask`, `search` and
`eval`; values resolve exactly or case-insensitively against the index
facets and unknown values are rejected. `search --snippets` requests
`attributesToCrop` / `attributesToHighlight` and prints
`_formatted.content`, falling back to full text. These are filter/UX
additions, not a measured retrieval change.

### Done when

Each item has a failing test that now passes, and `ruff check` / `pytest`
are green. No drive-by reformatting outside the Phase 4 format commit.

### Depends on

Phase 3 before the mtime shortcut, or the shortcut will skip files whose
chunking config changed. Phase 4 before Hypothesis. Phase 2 before calling
a filter change an improvement.

---

## Phase 7 — Ingestion-time curation `[x]`

Back-of-book indexes, tables of contents, bibliographies, copyright pages, and
similar matter match many queries without answering them. Exclude them at
ingest time instead of editing source files.

- [x] Match exact front/back-matter headings after normalizing case,
      punctuation, and a leading chapter/part number. `Index` matches;
      `Indexing` and `Index of Terms` do not.
- [x] Match any part of a Markdown heading hierarchy (`Book > Index`).
- [x] Detect index/TOC PDF pages from a first-line heading or many dotted
      leaders with page numbers.
- [x] Curate between extraction and chunking; log every skipped section/page.
- [x] Record a fully excluded source with zero chunks and remove chunks from
      any earlier sync.
- [x] `sync --keep-front-matter` disables exclusion; `--exclude-heading` adds
      labels.
- [x] Add `CURATION_VERSION`, `exclude_matter`, and extra headings to the sync
      fingerprint so existing sources are re-extracted.
- [x] Tests cover matching, opt-out, full exclusion, stale-chunk removal, and
      fingerprint fields.

Landed: `kb/curate.py` owns the rules; `kb/sync.py` applies them per file.
Exclusion is conservative by design: unknown extra words keep a section, so a
legitimate `Indexing` chapter is not lost. PDF indexes without dotted leaders
or a recognizable heading are not detected yet.

---

## Phase 8 — Verification gate `[ ]`

Run this at the end of each phase, not only at the end of the list.

- `[ ]` `uv lock` and `uv sync --locked` (after Phase 4).
- `[ ]` `ruff check` and `ruff format --check`.
- `[ ]` `uv run pytest -q` with no unknown-mark warning.
- `[ ]` README matches the commands that actually exist.
- `[ ]` Phase 1 operator step: `init` then `sync` on the live server, then
      record the Phase 2 baseline.

---

## Deferred

| Item | Why it waits |
| --- | --- |
| MMR / reranking | Phase 2 has to exist, and a labelled baseline from the real library has to exist. Tuning a reranker against three hand-written cases is noise. |
| OCR | README exclusion. Extraction already fails closed on empty PDFs. |
| Local / Ollama embedders | README exclusion. Would also change the fingerprint (Phase 3) and the template settings (Phase 1). |
| Tagging | README exclusion. No consumer. |
| File watching | README exclusion. Sync is already incremental once Phase 3 and the mtime shortcut exist. |
| Rename `injest.py` | Compatibility wrapper. The entry point `kb-ingest` is the spelling fix. |
| Facet pagination past 1,000 sources | Only if `sources` warns on a real library. |
| Graded relevance labels | Binary relevance is enough until the baseline says otherwise. |
| External vector store (Qdrant, Chroma, pgvector) | Meilisearch already stores the chunk vectors and runs hybrid search behind `kb/meili.py`. A second store means a parallel index, a second sync path, and chunk-id alignment for no measured gain. Revisit only after a concrete limitation (scale, latency, model support). |

## Non-goals for every phase

- No second search implementation beside `retrieve`.
- No secret in a command example, a test, a workflow, or this file.
- No change to index settings from `sync`. Settings stay on `init`.
- No "improvement" claim for a retrieval change that was not run through
  `ask.py eval` after Phase 2.
