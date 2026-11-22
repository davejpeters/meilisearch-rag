#!/usr/bin/env python3
"""Index PDF, EPUB and Markdown files into Meilisearch.

Commands
--------
init    Create the index and apply its schema (primary key, embedder, fields).
sync    Bring the index in line with a folder (add, replace, delete).
status  Show what the local manifest says has been indexed.
verify  Compare the manifest with the actual Meilisearch index.

``injest.py ~/Knowledge`` is accepted as shorthand for ``injest.py sync ~/Knowledge``.
Options may precede the command: ``injest.py --dry-run ~/Knowledge`` is the
same sync invocation.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from meilisearch.errors import MeilisearchError

from kb import meili
from kb.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, validate_chunking
from kb.config import (
    DEFAULT_BATCH_BYTES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_INDEX,
    DEFAULT_MAX_FILE_MB,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_S,
    DEFAULT_URL,
    ConfigError,
    Settings,
    meili_api_key,
    openai_api_key,
)
from kb.sync import run_sync, status_report, verify


def _command_names(parser: argparse.ArgumentParser) -> set[str]:
    """Return the subcommand names the parser defines."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices)
    return set()


def _option_arities(parser: argparse.ArgumentParser) -> dict[str, int]:
    """Map every option string to how many following tokens it consumes.

    Derived from the parser rather than maintained by hand, so a new option
    cannot drift out of sync with argv rewriting. Common options live on the
    subparsers, so the walk has to visit them too.
    """
    arities: dict[str, int] = {}
    seen: set[int] = set()
    stack = [parser]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                stack.extend(action.choices.values())
                continue
            if not action.option_strings:
                continue
            if action.nargs == 0:
                arity = 0
            elif isinstance(action.nargs, int):
                arity = action.nargs
            else:
                arity = 1
            for option in action.option_strings:
                arities[option] = arity
    return arities


def _find_command(argv: list[str], commands: set[str], arities: dict[str, int]) -> int | None:
    """Return the index of the first real command token, skipping option values."""
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in commands:
            return index
        if token == "--":
            return None  # everything after this is positional
        if token.startswith("-") and token != "-":
            if "=" in token and token.startswith("--"):
                consumes = 0
            else:
                consumes = arities.get(token, 0)
            index += 1 + consumes
            continue
        index += 1
    return None


def _normalise_argv(argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """Insert or move the subcommand so options may precede it.

    ``injest.py --url X sync DIR`` and ``injest.py --dry-run DIR`` both become
    the sync invocation they obviously mean, while a subcommand in position 0
    is left untouched.
    """
    argv = list(argv)
    if argv and argv[0] in ("-h", "--help"):
        return argv  # show top-level help, not help for an implied command

    commands = _command_names(parser)
    index = _find_command(argv, commands, _option_arities(parser))
    if index is None:
        return ["sync", *argv]
    if index == 0:
        return argv
    # `argparse` wants the command before its options.
    return [argv[index], *argv[:index], *argv[index + 1 :]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="injest.py",
        description="Maintain a Meilisearch index for a folder of documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--url",
        default=os.environ.get("MEILI_URL", DEFAULT_URL),
        help=f"Meilisearch URL (default: {DEFAULT_URL})",
    )
    common.add_argument(
        "--api-key",
        default=None,
        help="Meilisearch API key (default: $MEILI_API_KEY, then 'pass show')",
    )
    common.add_argument(
        "--ca-bundle",
        default=os.environ.get("MEILI_CA_BUNDLE"),
        help="PEM bundle used to verify the Meilisearch TLS certificate",
    )
    common.add_argument(
        "--index",
        default=DEFAULT_INDEX,
        help=f"Index name (default: {DEFAULT_INDEX})",
    )
    common.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_S,
        metavar="SECONDS",
        help=f"Maximum wait for one Meilisearch task (default: {DEFAULT_TIMEOUT_S})",
    )

    init_parser = subparsers.add_parser(
        "init", parents=[common], help="create the index and apply its schema"
    )
    init_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"OpenAI embedding model (default: {DEFAULT_MODEL})",
    )
    init_parser.add_argument(
        "--recreate",
        action="store_true",
        help="delete the existing index first (destroys all indexed data)",
    )
    init_parser.add_argument("--yes", "-y", action="store_true", help="do not ask for confirmation")
    init_parser.set_defaults(handler=cmd_init)

    sync_parser = subparsers.add_parser(
        "sync", parents=[common], help="index new and changed files, remove deleted ones"
    )
    sync_parser.add_argument("docs_folder", type=Path, help="folder containing documents")
    sync_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would change without touching Meilisearch",
    )
    sync_parser.add_argument(
        "--reindex",
        action="store_true",
        help="re-extract every source even if its content is unchanged",
    )
    sync_parser.add_argument(
        "--rehash",
        action="store_true",
        help="hash every source even when its size and mtime are unchanged",
    )
    sync_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"target characters per chunk (default: {DEFAULT_CHUNK_SIZE})",
    )
    sync_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"overlap between chunks in characters (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    sync_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"documents per upload request (default: {DEFAULT_BATCH_SIZE})",
    )
    sync_parser.add_argument(
        "--batch-bytes",
        type=int,
        default=DEFAULT_BATCH_BYTES,
        help=f"maximum bytes per upload request (default: {DEFAULT_BATCH_BYTES})",
    )
    sync_parser.add_argument(
        "--max-file-mb",
        type=int,
        default=DEFAULT_MAX_FILE_MB,
        help=f"skip files larger than this (default: {DEFAULT_MAX_FILE_MB} MB)",
    )
    sync_parser.add_argument(
        "--keep-front-matter",
        action="store_true",
        help="also index indexes, tables of contents, bibliographies, and similar matter",
    )
    sync_parser.add_argument(
        "--exclude-heading",
        action="append",
        default=[],
        metavar="TITLE",
        help="additional section heading to exclude (repeatable)",
    )
    sync_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path (default: <docs_folder>/.kb-ingest/manifest.sqlite)",
    )
    sync_parser.add_argument(
        "--encoding",
        default=None,
        help="fallback encoding for text files that are not valid UTF-8",
    )
    sync_parser.set_defaults(handler=cmd_sync)

    for name, handler, help_text in (
        ("status", cmd_status, "show the contents of the local manifest"),
        ("verify", cmd_verify, "compare the manifest with the Meilisearch index"),
    ):
        sub = subparsers.add_parser(name, parents=[common], help=help_text)
        sub.add_argument("docs_folder", type=Path, help="folder containing documents")
        sub.add_argument("--manifest", type=Path, default=None, help="manifest path")
        sub.set_defaults(handler=handler)

    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    manifest = getattr(args, "manifest", None)
    settings = Settings(
        url=args.url,
        api_key=args.api_key,
        ca_bundle=Path(args.ca_bundle).expanduser() if args.ca_bundle else None,
        index=args.index,
        manifest=Path(manifest).expanduser() if manifest else None,
        timeout_s=args.timeout,
    )

    if args.command == "sync":
        validate_chunking(args.chunk_size, args.overlap)
        settings = replace(
            settings,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
            batch_bytes=args.batch_bytes,
            max_file_mb=args.max_file_mb,
            encoding=args.encoding,
            exclude_matter=not args.keep_front_matter,
            excluded_headings=tuple(
                heading.strip() for heading in args.exclude_heading if heading.strip()
            ),
        )
    if args.command == "init":
        settings = replace(settings, model=args.model)
    return settings


def cmd_init(args: argparse.Namespace) -> int:
    settings = replace(settings_from_args(args), api_key=meili_api_key(args.api_key))
    client = meili.build_client(settings)
    meili.ensure_server_version(client)

    if args.recreate:
        if not args.yes:
            if not sys.stdin.isatty():
                raise ConfigError("--recreate requires --yes when stdin is not a terminal")
            answer = input(f"Delete and rebuild index '{settings.index}'? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("Aborted.")
                return 1
        if meili.index_exists(client, settings.index):
            task = client.delete_index(settings.index)
            meili.wait_for_task(
                client,
                task,
                timeout_ms=settings.timeout_ms,
                label=f"deleting index '{settings.index}'",
            )

    meili.ensure_index(client, settings.index, timeout_ms=settings.timeout_ms)
    meili.configure_index(client, settings.index, settings, openai_api_key())

    print(f"Index '{settings.index}' is ready.")
    print("  Primary key:  id")
    print(f"  Embedder:     {settings.embedder} ({settings.model})")
    print(f"  Searchable:   {', '.join(meili.SEARCHABLE_ATTRIBUTES)}")
    print(f"  Filterable:   {', '.join(meili.FILTERABLE_ATTRIBUTES)}")
    print("Run 'injest.py sync <folder>' to index documents.")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    settings = settings_from_args(args)
    if args.dry_run:
        stats = run_sync(
            settings,
            args.docs_folder,
            client=None,
            dry_run=True,
            reindex=args.reindex,
            rehash=args.rehash,
        )
        return 0 if stats.failed == 0 else 1

    settings = replace(settings, api_key=meili_api_key(args.api_key))
    client = meili.build_client(settings)
    stats = run_sync(
        settings,
        args.docs_folder,
        client=client,
        reindex=args.reindex,
        rehash=args.rehash,
    )
    return 0 if stats.failed == 0 else 1


def cmd_status(args: argparse.Namespace) -> int:
    return status_report(settings_from_args(args), args.docs_folder)


def cmd_verify(args: argparse.Namespace) -> int:
    settings = replace(settings_from_args(args), api_key=meili_api_key(args.api_key))
    client = meili.build_client(settings)
    return 0 if verify(settings, args.docs_folder, client=client) else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    argv = _normalise_argv(sys.argv[1:] if argv is None else argv, parser)

    args = parser.parse_args(argv)

    try:
        return args.handler(args)
    except (ConfigError, MeilisearchError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
