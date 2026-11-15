# Roadmap

Living plan for retrieval quality, reproducibility, and a feedback loop.
Status lives here. `PLAN.md` is the short checkbox view of the same phases;
if the two disagree, this file wins.

Status: `[ ]` not started · `[~]` in progress · `[x]` done

Last updated: 2026-11-15.

## Baseline

Reviewed against the working tree on 2026-11-15.

- Suite: **131 passed, 1 deselected** (`uv run pytest -q`). The deselected
  test is the opt-in Meilisearch integration check. `pytest -m integration`
  selects it and skips it unless `MEILI_INTEGRATION_URL` is set. No
  unknown-mark warning.
- `ruff check` is clean.
- `ruff format --check` would rewrite **13 files**. There is no `[tool.ruff]`
  config, so that is the default 88-column style, not a project decision.
- Architecture is unchanged and worth keeping: `extract → chunk → manifest →
  Meili`, with per-file failure isolation. Meilisearch stays behind `kb/meili.py`.
- `format_passages` is committed (`cc890a8`, `89297a8`). The review's "commit
  that first" step is done.

Do not treat the in-progress Phase 1 diff as committed. It is unstaged.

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

## Phase 1 — Retrieval settings the server actually applies `[~]`

Code is closed. The live server has not been updated from this environment:
no `MEILI_API_KEY`, no `pass` entry `meilisearch/admin_apikey`, and no
`~/Knowledge`. Until `init` runs against the real index, the embedder is still
seeing the first 400 bytes.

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

### Operator step — still open

`init` is the only command that writes settings. Until it runs against the
live index, the server is still truncating at 400 bytes. Changing
`documentTemplateMaxBytes` makes Meilisearch regenerate embeddings; that can
take a while and costs embedding-provider calls. Then `sync` the library.
`sync` does not re-upload files whose content hash is unchanged, and it does
not apply settings. Do not put the API key on the command line.

```sh
./injest.py init
./injest.py sync ~/Knowledge
```

Mark this phase `[x]` only after `init` has been run on the real server.

### Done when

- `[x]` Default `pytest` is green with no unknown-mark warning.
- `[x]` `ruff check` is clean.
- `[x]` README names the 1.11 floor and the reindex.
- `[ ]` `init` has been run on the real server.

### Out of scope

Paginating `get_documents` for libraries past 1,000 sources. Revisit only if
`sources` warns on a real library. Do not build it speculatively.

---

## Phase 2 — Retrieval eval harness `[x]`

The harness is in. No baseline has been recorded: the example cases are not
labels for this library, and Phase 1's `init` has not run. Do not invent a
number.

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
- `[x]` README says the baseline has not been recorded and gives the command.
      No invented numbers. `eval/baseline.json` does not exist.

### Depends on

Phase 1 applied on the server, if the baseline is meant to mean anything.
The code can land before the reindex; the baseline cannot.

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

## Phase 4 — Packaging, format, CI `[ ]`

Runtime deps live in `[dependency-groups].dev`. There is no
`[build-system]` or `[project.scripts]`. `uv sync --no-dev` installs a
project with no dependencies. `requirements.txt` duplicates
`pyproject.toml`, and the README install path bypasses `uv.lock`.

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

- `uv sync --locked` and `uv sync --locked --no-dev` both produce an
  environment that imports `kb`.
- `uv lock` is updated and committed.
- CI config exists and the three local commands it runs are green.
- README no longer mentions `requirements*.txt` or Python 3.11.

### Depends on

Nothing. Do it before Phase 5 and 6 so those diffs are not mixed with a
reformat.

---

## Phase 5 — CLI dispatch `[ ]`

`ask.py` prepends `ask` only when **no** argument is a subcommand name.
`./ask.py what is search` fails with `invalid choice: 'what'`. The quoted
form works, which hides the bug.

`injest.py` inserts `sync` only when `argv[0]` is not a flag.
`./injest.py --dry-run ~/Knowledge` fails because the flag precedes the
folder. `./injest.py ~/Knowledge` works.

### Shape

- `ask.py`: the first token decides. If it is not a subcommand, `-h`, or
  `--help`, prepend `ask`. Delete the `any(arg in SUBCOMMANDS)` clause.
  `./ask.py search …` and `./ask.py --list-sources` keep working.
- `injest.py`: insert `sync` when no command token is present, including
  when options come first. Derive option arity from the parser (options
  that take a value consume the next token). `--url X sync DIR` must still
  parse as sync. Do not keep a hand-written list of flags next to the
  parser; it will drift.
- Tests for both helpers, including `what is search` and
  `--dry-run <folder>`.

### Done when

Those two invocations exit 0 in tests (dry-run / fake index), and a
subcommand in position 0 is never rewritten.

---

## Phase 6 — Correctness, security, performance `[ ]`

Independent items. One commit each. None of them change the retrieval
number except the filters, which should be measured with Phase 2 if they
land after it.

### Chunk budget `[ ]`

`_merge_tiny_tail` can exceed `chunk_size`
(`chunk_blocks(["A"*740, "B"*740, "C"*100], 1500, 200)` → one 1,584-character
chunk). If the merge would exceed `chunk_size`, leave the tail alone.
Property test (Hypothesis): every emitted chunk has length ≤ `chunk_size`,
overlap < `chunk_size`, and concatenating chunks with overlap removed
covers the input blocks. Fix `test_does_not_split_words`: the
`or chunk.strip()` disjunct is always true.

### Secrets and errors `[ ]`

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

### Prompt and generation `[ ]`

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

### Sync cost `[ ]`

- Manifest stores `size` and `mtime_ns`. Hash a file only when either
  differs from the stored value, or when `--rehash` is set. A fingerprint
  mismatch (Phase 3) still re-extracts; the mtime shortcut must not hide
  that.
- `discover_files` streams the walk. Sorting the whole tree is only
  required for stable output; sort the relative paths after the walk if a
  test depends on order, but do not materialize `rglob` into a list first
  if the tree is large. Measure before adding a clever cache.

### Retrieval UX `[ ]`

- `--source-type` and `--language` on `ask` and `search`. Both fields are
  already filterable. Reject unknown values the same way `--source` rejects
  an unknown path.
- `search --snippets` prints `_formatted` crop/highlight when the server
  returns it, and falls back to the current full-text view when it does not.

### Done when

Each item has a failing test that now passes, and `ruff check` / `pytest`
are green. No drive-by reformatting outside the Phase 4 format commit.

### Depends on

Phase 3 before the mtime shortcut, or the shortcut will skip files whose
chunking config changed. Phase 4 before Hypothesis. Phase 2 before calling
a filter change an improvement.

---

## Phase 7 — Verification gate `[ ]`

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

## Non-goals for every phase

- No second search implementation beside `retrieve`.
- No secret in a command example, a test, a workflow, or this file.
- No change to index settings from `sync`. Settings stay on `init`.
- No "improvement" claim for a retrieval change that was not run through
  `ask.py eval` after Phase 2.
