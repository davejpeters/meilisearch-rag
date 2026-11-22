from __future__ import annotations

from types import SimpleNamespace

import pytest

from injest import (
    _command_names,
    _normalise_argv,
    _option_arities,
    build_parser,
    main,
    settings_from_args,
)


def test_command_names_come_from_the_parser():
    assert _command_names(build_parser()) == {"init", "sync", "status", "verify"}


def test_option_arities_come_from_the_parser():
    arities = _option_arities(build_parser())

    assert arities["--dry-run"] == 0
    assert arities["--reindex"] == 0
    assert arities["--yes"] == 0
    assert arities["--url"] == 1
    assert arities["--chunk-size"] == 1
    assert arities["--manifest"] == 1


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["/tmp/library"], ["sync", "/tmp/library"]),
        (["--dry-run", "/tmp/library"], ["sync", "--dry-run", "/tmp/library"]),
        (
            ["--url", "http://meili.test", "sync", "/tmp/library"],
            ["sync", "--url", "http://meili.test", "/tmp/library"],
        ),
        (
            ["--url", "status", "sync", "/tmp/library"],
            ["sync", "--url", "status", "/tmp/library"],
        ),
        (["--url", "sync", "/tmp/library"], ["sync", "--url", "sync", "/tmp/library"]),
        (["sync", "/tmp/library"], ["sync", "/tmp/library"]),
        (["--help"], ["--help"]),
        ([], ["sync"]),
    ],
)
def test_normalise_argv_inserts_or_moves_the_command(argv, expected):
    assert _normalise_argv(argv, build_parser()) == expected


def test_init_settings_do_not_require_a_manifest_option():
    args = build_parser().parse_args(["init", "--index", "kb"])
    settings = settings_from_args(args)

    assert settings.index == "kb"
    assert settings.model == "text-embedding-3-small"
    assert settings.manifest is None


def test_sync_settings_include_chunk_and_batch_options():
    args = build_parser().parse_args(
        [
            "sync",
            "/tmp/library",
            "--chunk-size",
            "500",
            "--overlap",
            "50",
            "--batch-size",
            "10",
            "--batch-bytes",
            "1000",
            "--max-file-mb",
            "5",
        ]
    )
    settings = settings_from_args(args)

    assert settings.chunk_size == 500
    assert settings.overlap == 50
    assert settings.batch_size == 10
    assert settings.batch_bytes == 1000
    assert settings.max_file_mb == 5


def test_sync_curation_options_are_forwarded():
    args = build_parser().parse_args(
        [
            "sync",
            "/tmp/library",
            "--exclude-heading",
            "Colophon",
            "--exclude-heading",
            "  Epigraph  ",
        ]
    )
    settings = settings_from_args(args)

    assert settings.exclude_matter is True
    assert settings.excluded_headings == ("Colophon", "Epigraph")

    settings = settings_from_args(
        build_parser().parse_args(["sync", "/tmp/library", "--keep-front-matter"])
    )
    assert settings.exclude_matter is False


def test_invalid_chunk_parameters_are_rejected_at_parse_time():
    args = build_parser().parse_args(
        ["sync", "/tmp/library", "--chunk-size", "100", "--overlap", "100"]
    )

    with pytest.raises(ValueError, match="overlap"):
        settings_from_args(args)


def test_legacy_invocation_without_subcommand_is_a_dry_run(tmp_path):
    (tmp_path / "doc.md").write_text("# Doc\n\nSome content.\n", encoding="utf-8")

    assert main([str(tmp_path), "--dry-run"]) == 0
    assert not (tmp_path / ".kb-ingest").exists()


def test_dry_run_flag_before_folder_is_still_a_sync(tmp_path):
    (tmp_path / "doc.md").write_text("# Doc\n\nSome content.\n", encoding="utf-8")

    assert main(["--dry-run", str(tmp_path)]) == 0
    assert not (tmp_path / ".kb-ingest").exists()


def test_options_before_the_command_are_kept_with_it(tmp_path):
    (tmp_path / "doc.md").write_text("# Doc\n\nSome content.\n", encoding="utf-8")

    argv = ["--url", "http://meilisearch.test", "sync", str(tmp_path), "--dry-run"]

    assert main(argv) == 0
    assert not (tmp_path / ".kb-ingest").exists()


def test_sync_reindex_flag_is_forwarded(tmp_path, monkeypatch):
    import injest

    calls: dict[str, object] = {}

    def fake_run_sync(settings, root, *, client, dry_run=False, reindex=False, rehash=False):
        calls.update(client=client, dry_run=dry_run, reindex=reindex, rehash=rehash)
        return SimpleNamespace(failed=0)

    monkeypatch.setattr(injest, "run_sync", fake_run_sync)

    assert main(["sync", str(tmp_path), "--reindex", "--dry-run"]) == 0
    assert calls == {"client": None, "dry_run": True, "reindex": True, "rehash": False}


def test_sync_rehash_flag_is_forwarded(tmp_path, monkeypatch):
    import injest

    calls: dict[str, object] = {}

    def fake_run_sync(settings, root, *, client, dry_run=False, reindex=False, rehash=False):
        calls.update(client=client, dry_run=dry_run, reindex=reindex, rehash=rehash)
        return SimpleNamespace(failed=0)

    monkeypatch.setattr(injest, "run_sync", fake_run_sync)

    assert main(["sync", str(tmp_path), "--rehash", "--dry-run"]) == 0
    assert calls == {"client": None, "dry_run": True, "reindex": False, "rehash": True}


def test_init_wires_index_creation_and_settings(monkeypatch):
    import injest

    calls: dict[str, object] = {}
    monkeypatch.setattr(injest, "meili_api_key", lambda value=None: "meili-key")
    monkeypatch.setattr(injest, "openai_api_key", lambda value=None: "openai-key")
    monkeypatch.setattr(
        injest.meili, "build_client", lambda settings: calls.setdefault("client", settings)
    )
    monkeypatch.setattr(
        injest.meili,
        "ensure_index",
        lambda client, name, timeout_ms: calls.setdefault("ensure", name),
    )
    monkeypatch.setattr(
        injest.meili,
        "configure_index",
        lambda client, name, settings, key: calls.setdefault("configure", (name, key)),
    )

    args = build_parser().parse_args(["init", "--index", "kb"])

    assert injest.cmd_init(args) == 0
    assert calls["ensure"] == "kb"
    assert calls["configure"] == ("kb", "openai-key")
    assert calls["client"].api_key == "meili-key"
