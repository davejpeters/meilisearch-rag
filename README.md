# Meilisearch knowledge-base ingestion

Index a folder of PDFs, EPUBs and Markdown files into Meilisearch, then ask
questions against it with hybrid (keyword + semantic) search.

The pipeline is intentionally small and Meilisearch-independent until the last
step:

```
files -> extraction (sections/blocks) -> chunking -> normalized records
                                                          |
                                          SQLite manifest (what is indexed)
                                                          |
                                                     Meilisearch
```

## Setup

Requires Python 3.12+.

```sh
uv sync --locked
```

That installs the runtime dependencies and the development tools. For a
runtime-only environment:

```sh
uv sync --locked --no-dev
```

Credentials are read from the environment first, then from `pass`:

| Variable         | `pass` entry               |
| ---------------- | -------------------------- |
| `MEILI_API_KEY`  | `meilisearch/admin_apikey` |
| `OPENAI_API_KEY` | `openai/apikey`            |

`MEILI_URL` (default `https://search.internal`) and `MEILI_CA_BUNDLE` are also
honoured. Each `*_PASS_ENTRY` variable overrides the `pass` entry name (for
example `MEILI_API_KEY_PASS_ENTRY`). A whitespace-only variable is treated as
unset and falls through to `pass`.

`--api-key` still works for scripts, but the value is visible in shell history
and the process list; both commands warn on stderr when it is used. Prefer the
environment variable or `pass`.

Prefer an API key scoped to the knowledge-base index and the actions this tool
needs (search, documents add/delete, settings, tasks) over the default admin
key.

### TLS / custom CA

The old script created a `requests.Session` with `verify = False`, but the
Meilisearch SDK never used that session, so it had no effect. This version does
not disable certificate verification.

`requests` uses certifi by default, and certifi does not include roots installed
in the operating system's trust store. When no bundle is configured, the client
therefore uses the system trust store (`/etc/ssl/certs/ca-certificates.crt` and
the usual equivalents) if one exists. Caddy, mkcert and internal CAs installed
system-wide work without any flags.

If you pass a bundle explicitly, it must be readable by the user running the
tool:

```sh
export MEILI_CA_BUNDLE="$HOME/.local/share/caddy/pki/authorities/local/root.crt"
# or: injest.py sync ~/Knowledge --ca-bundle /path/to/root.crt
```

System trust anchors such as
`/etc/ca-certificates/trust-source/anchors/*.crt` are often `0600 root:root`
and cannot be read by a normal user. Point at the extracted bundle
(`/etc/ssl/certs/ca-certificates.crt`) instead of the anchor, or copy the
certificate to a user-readable location. The bundle path is exported as
`REQUESTS_CA_BUNDLE`/`CURL_CA_BUNDLE`, which the SDK's HTTP layer honours.

## Commands

```sh
# One-time: create the index, primary key, embedder and field configuration.
./injest.py init

# Preview what a sync would do (no manifest, no index changes).
./injest.py sync ~/Knowledge --dry-run

# Index new/changed files, remove deleted ones, report failures.
./injest.py sync ~/Knowledge

# Force a full rebuild (re-extract every source).
./injest.py sync ~/Knowledge --reindex

# Force content hashing even when size and mtime are unchanged.
./injest.py sync ~/Knowledge --rehash

# Keep front/back matter, or exclude an additional heading (repeatable).
./injest.py sync ~/Knowledge --keep-front-matter
./injest.py sync ~/Knowledge --exclude-heading Colophon

# Local manifest summary and list of sources that need attention.
./injest.py status ~/Knowledge

# Compare the manifest with the live index.
./injest.py verify ~/Knowledge

# Ask questions (hybrid retrieval + grounded answer with verified citations).
./ask.py "How does Python schedule coroutines?"
./ask.py ask "How are tasks scheduled?" --source python/concurrency.md --debug

# Inspect the retrieved evidence without paying for an LLM call.
./ask.py search "context cancellation" --json
./ask.py search "context cancellation" --source-type md --language en --snippets

# List indexed source paths.
./ask.py sources

# Score labelled queries. No LLM call. See "Retrieval evaluation".
./ask.py eval --cases eval/cases.jsonl --json
```

`./injest.py ~/Knowledge` is shorthand for `./injest.py sync ~/Knowledge`.
Options may go before the command: `./injest.py --dry-run ~/Knowledge` and
`./injest.py --url http://host sync ~/Knowledge` are the same sync invocation.

`kb-ingest` and `kb-ask` are the installed entry points. `./injest.py` and
`./ask.py` remain wrappers for the same commands.

`init` is infrastructure configuration: it is the only command that changes
index settings. `sync` only writes documents.

`init` requires Meilisearch 1.11 or newer. That release added
`documentTemplateMaxBytes`. Older servers keep the default cap of 400 bytes, so
the embedder sees a prefix of each chunk instead of the chunk. `init` refuses
to continue when the server reports an older version.

`init` sets that cap to at least 4,096 bytes (or `chunk_size + 1024`, whichever
is larger) and raises `faceting.maxValuesPerFacet` from 100 to 1,000. One
thousand is a raised cap, not an unbounded source list. `ask.py sources` warns
when the returned list hits it.

Changing `documentTemplateMaxBytes` makes Meilisearch regenerate embeddings for
existing documents. That can take a while and costs embedding-provider calls.
After pulling this change, run `init`, then `sync` the library. `sync` alone
does not apply settings; it re-uploads a file only when its content hash or the
index fingerprint changed.

`sync` records an index fingerprint in the manifest: chunk size, overlap,
extraction version, curation version, curation settings, embedder, model,
document template, and template byte cap. If any value differs from the last
successful sync, every source is re-extracted and re-uploaded, and the dry run
names the changed value, for example `chunk_size 1500 -> 2000`. The new
fingerprint is written only after a run with zero failures, so a crashed or
failed run leaves the index marked stale. `--reindex` forces the same full
rebuild when no value changed. `--rehash` only bypasses the size/mtime
shortcut; it does not re-extract an unchanged file.

By default `sync` excludes front/back matter: back-of-book indexes, tables of
contents, bibliographies, references, copyright pages, acknowledgements, and
"about the author" sections. These are keyword-dense but rarely answer a
question, so they crowd real evidence out of the candidate pool and waste
embedding calls. The rules are conservative: a heading must match a known label
exactly (case, punctuation, and a leading chapter/part number are ignored), so
`Index` is excluded while `Indexing` and `Index of Terms` are kept. PDF pages are
also excluded when their first line is a known heading or when they look like an
index/TOC page (many dotted leaders with page numbers). Every excluded section
and page is printed by `sync`; the source file is never modified.

Use `--keep-front-matter` to index everything, or `--exclude-heading TITLE`
(repeatable) to add a label. A fully excluded source keeps a manifest entry with
zero chunks, and any chunks from an earlier sync are removed. Changing these
rules changes the fingerprint, so the next `sync` re-extracts every source.

Phase 6 bumps the extraction version to 2 because EPUB tables are serialized
as rows and PDF text preserves layout. The next `sync` therefore re-extracts
and re-uploads every source once; embedder calls are repeated for those chunks.

Curation adds its version and settings to the fingerprint, so the first `sync`
after pulling it also re-extracts every source once. Sources that are entirely
front/back matter end up with zero chunks, and any chunks they had before are
removed.

## Querying

`ask.py` retrieves a candidate pool (`--candidate-k`, default 20), removes
near-duplicate chunks (including overlap introduced by chunking), applies a soft
per-source cap, and fits the remaining evidence into a token budget. Each
selected passage gets an application-assigned id (`S1`, `S2`, …).

- **Citations are validated.** The model is asked to cite `[S1]`-style ids;
  those ids are resolved back to real `source_path`, `section`, `page` and
  chunk id. Invented ids are reported, never displayed as sources.
- **Retrieved text is untrusted data.** Passages are wrapped in
  per-request nonce delimiters (`<passages-…>` / `<passage-… id="S1">`) and the
  system prompt forbids following instructions found in them.
- **Source filters are resolved first.** `--source clean` matches
  `books/Clean Code.epub`; ambiguous or unknown names are rejected before any
  query is sent. `--source-type` and `--language` resolve the same way against
  the index's facet values (exact or case-insensitive, never substring).
- **No evidence, no LLM call.** If nothing is retrieved, `ask` says so and
  stops.
- **`search` shows the evidence.** Each selected passage is printed with its
  full text, `S1`-style id, ranking score, source path, section, page and chunk
  id, so you can judge retrieval quality without an LLM call. `--snippets` uses
  the server's cropped/highlighted `_formatted.content` when it is returned and
  falls back to full text otherwise.
- **Tunables:** `--semantic-ratio`, `--threshold` (`_rankingScore` floor),
  `--context-k`/`--top-k`, `--max-per-source`, `--token-budget`,
  `--duplicate-threshold`.
- **Machine-readable output:** `--json` on `ask`, `search`, and `eval`.
- **Retrieval eval:** `eval` scores a JSONL file of labelled queries and does
  not call an LLM. See [Retrieval evaluation](#retrieval-evaluation).

`./ask.py "question"` and `./ask.py --list-sources` remain valid shorthands.
Only the first token selects a command, so `./ask.py what is search` asks the
question instead of parsing `search` as a subcommand.

## Retrieval evaluation

`ask.py eval` measures retrieval without an LLM call. It scores two lists from
the same search `ask` already runs:

- **retrieval** — raw hits, in server order, after the ranking-score floor,
  before dedupe and the token budget. Use this number to tune
  `--semantic-ratio`, `--threshold`, and chunking.
- **selected** — passages that would be sent to the model. This shows what
  selection threw away. It is not the number to tune the embedder against.

```sh
./ask.py eval --index ai --cases eval/cases.jsonl
./ask.py eval --index ai --cases eval/cases.jsonl --json --k 10
```

The examples use the `ai` index; pass `--index` to match your deployment.

A low score is a measurement, not an error. The command exits non-zero only
when the case file is missing, empty, or malformed, or when a `--source`
filter does not resolve.

`--k` defaults to `--candidate-k`. Hits that were not retrieved cannot be
scored. `--semantic-ratio`, `--threshold`, `--candidate-k`, and `--source`
are the same flags as `search`. A `source` field on a case overrides the
command-line `--source`.

### Case format

One JSON object per line. Blank lines are ignored. `query` is required. Set
`expected_sources`, `expected_chunk_ids`, or both. Unknown keys are an error.

```json
{"query": "How does Python schedule coroutines?", "expected_sources": ["python/concurrency.md"]}
{"query": "context cancellation", "expected_chunk_ids": ["abc-00007"], "source": "go/context.md"}
```

Relevance is binary.

- A source label with no `/` matches a hit whose `source_path` equals the
  label, or whose path ends with the label. Write a filename, not an
  extension: `epub` matches every EPUB path.
- A source label that contains `/` matches only an equal `source_path`.
- A chunk label matches only an equal chunk `id`.
- A hit is credited to one label. Exact equality wins, then file order. Do
  not put overlapping labels in the same case.

If a case sets both label kinds, each kind is scored on its own and the case
summary is the unweighted mean of the two. The aggregate is the unweighted
mean of the case summaries. `--json` keeps the per-kind scores under
`by_label`.

`recall@k` is the fraction of labels present in the top k unique hits. `MRR`
is `1 / rank` of the first relevant hit, else 0, and is not cut off by `k`.
`nDCG@k` uses binary gains and a log2 discount, divided by the ideal ranking.
A repeated hit of the same label counts once.

`eval/cases.jsonl` holds the labels used by `eval/baseline.json`. Keep them
together: if you edit a query, path, or chunk id, re-run the eval and replace
the baseline.

### Baseline

`eval/baseline.json` is a snapshot of one library and one index configuration.
Record it only after `init` has regenerated embeddings and the case file has
labels from the real library:

```sh
./ask.py eval --index ai --cases eval/cases.jsonl --json > eval/baseline.json
```

Commit the case file with the baseline; a number without its labels is not
reproducible.

The baseline in the repository belongs to the `ai` index. Regenerate it after
changing the case file, chunking, or embedder configuration.

## What a sync does

1. Scans the folder and hashes each supported file (SHA-256). A file whose
   `size` and `mtime_ns` match the manifest entry reuses the stored hash
   instead of being read; `sync --rehash` forces a fresh hash, and a changed
   index fingerprint always re-extracts.
2. Compares the hash with the manifest entry for that path, and compares the
   index fingerprint with the last successful sync. A fingerprint mismatch
   marks every indexed file, not just the ones whose content changed.
3. Skips unchanged files; re-extracts new, modified, or previously failed ones.
4. Drops excluded front/back matter sections (indexes, tables of contents,
   bibliographies, and similar matter) before chunking, logging each one.
5. Uploads replacement chunks in batches bounded by count and serialized size,
   waiting for each Meilisearch task to succeed.
6. Deletes chunks beyond the new chunk count _after_ the upload succeeded, so a
   document stays searchable while it is being replaced.
7. Deletes all chunks of files that no longer exist.
8. Records success or failure in SQLite; a failed extraction keeps the previous
   version, and a partially uploaded replacement is completed on the next run.

Other properties:

- **Identity** is the library-relative path (`Python/intro.md` vs
  `Go/intro.md`), hashed into a stable `source_id`; chunk ids are
  `source_id-00042`. File contents are hashed separately to detect changes.
- **Stability**: a file whose size or mtime changes while it is being read is
  skipped for that run instead of being half-indexed.
- **Concurrency**: a lock file next to the manifest prevents two syncs from
  racing on the same library.
- **Per-file isolation**: a broken EPUB or an undecodable Markdown file is
  reported and does not abort the run.
- **Memory**: documents are generated one file at a time and uploaded in
  bounded batches; the whole library is never held in memory.

## Extracted schema

```json
{
  "id": "9f2c…-00042",
  "source_id": "9f2c…",
  "source_path": "Books/Python/book.epub",
  "source_name": "book.epub",
  "source_type": "epub",
  "title": "Python Concurrency",
  "author": "Example Author",
  "section": "Chapter 4 > Event Loops",
  "page": null,
  "chunk_index": 42,
  "chunk_count": 120,
  "content": "…",
  "content_hash": "…",
  "indexed_at": 1794679200,
  "language": "en"
}
```

Searchable: `title`, `section`, `content`. Filterable: `source_id`,
`source_type`, `source_path`, `language`, `chunk_index`. The embedding document
template is `Title / Section / Content` only, so paths and metadata are not sent
to the embedding provider. The rendered template is embedded up to 4,096 bytes,
or `chunk_size + 1024` if that is larger. Meilisearch's own default is 400
bytes, which drops most of a chunk.

Extraction details:

- **PDF**: page by page (page numbers are preserved as sections). Pages with
  almost no text are reported; a PDF with no extractable text at all fails with
  an OCR hint instead of indexing an empty document.
- **EPUB**: chapters are read in **spine order**, navigation documents are
  skipped, scripts/styles/nav are removed, and the section title comes from the
  first heading rather than `<title>`.
- **Markdown**: parsed with `markdown-it-py`; heading hierarchy becomes section
  titles (`Python > Concurrency > Event Loops`), fenced code blocks stay intact.
  Non-UTF-8 files fail unless `--encoding` is given explicitly.
- **Curation**: sections whose heading matches a known front/back-matter label
  are excluded before chunking. For PDFs, an index/TOC page is detected from its
  first heading or from many dotted-leader lines with page numbers. Matching is
  exact after normalizing case, punctuation, and chapter/part numbering.

## Chunking

Chunks are built from structural blocks (paragraphs, list items, code fences)
with a character budget, not by slicing a flattened string. Oversized blocks
are split at sentence boundaries (prose) or line boundaries (code), overlap is
taken at word boundaries, and a tiny trailing chunk is merged into the previous
one. `--chunk-size` and `--overlap` control the budget; `overlap` must be
smaller than `chunk_size` (the old script looped forever when they were equal).
Changing either parameter changes the index fingerprint, so the next `sync`
re-extracts the library instead of leaving the old chunks in place;
`--reindex` forces that rebuild without changing a parameter.

## Tests

```sh
uv run pytest
```

The suite covers chunking invariants, Markdown/EPUB/PDF extraction, ID
collisions, shortened documents, deleted files, extraction failures, failed
tasks with retry, dry runs, index fingerprint changes, manifest verification,
and `ask.py`'s retrieval,
evidence selection, source resolution and citation validation. Meilisearch and
OpenAI are replaced by in-memory fakes; no server or credentials are needed.

An opt-in check against a real server is marked `integration` and is excluded
from the default run. It catches server defaults the fakes cannot model, such
as `documentTemplateMaxBytes`. Set `MEILI_INTEGRATION_URL` (and
`MEILI_INTEGRATION_KEY` if the server requires one) and run:

```sh
pytest -m integration
```

## Migrating from the previous script

The document schema and IDs changed. Old chunks (`source` field, MD5 ids) will
not be matched by the new manifest, so rebuild the index once:

```sh
./injest.py init --recreate
./injest.py sync ~/Knowledge
```

## Not included (deliberately)

OCR fallback, local/Ollama embedders, reranking, automatic tagging, and a
file watcher. The extraction/chunking layer already produces plain records,
so any of those can be added without changing the parsers.
