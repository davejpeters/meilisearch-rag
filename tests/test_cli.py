from __future__ import annotations

from types import SimpleNamespace

import pytest

from injest import build_parser, main, settings_from_args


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


def test_sync_reindex_flag_is_forwarded(tmp_path, monkeypatch):
    import injest

    calls: dict[str, object] = {}

    def fake_run_sync(settings, root, *, client, dry_run=False, reindex=False):
        calls.update(client=client, dry_run=dry_run, reindex=reindex)
        return SimpleNamespace(failed=0)

    monkeypatch.setattr(injest, "run_sync", fake_run_sync)

    assert main(["sync", str(tmp_path), "--reindex", "--dry-run"]) == 0
    assert calls == {"client": None, "dry_run": True, "reindex": True}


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
