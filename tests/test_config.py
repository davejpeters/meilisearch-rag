from __future__ import annotations

from types import SimpleNamespace

from kb import config


def test_environment_secret_is_stripped(monkeypatch):
    monkeypatch.setenv("MEILI_API_KEY", "  secret  ")

    assert config.load_secret("MEILI_API_KEY", "entry") == "secret"


def test_whitespace_only_environment_value_falls_through_to_pass(monkeypatch):
    monkeypatch.setenv("MEILI_API_KEY", "   \t ")
    calls = {}

    def fake_run(args, **kwargs):
        calls["args"] = args
        return SimpleNamespace(stdout="from-pass\n")

    monkeypatch.setattr(config.subprocess, "run", fake_run)

    assert config.load_secret("MEILI_API_KEY", "meilisearch/admin_apikey") == "from-pass"
    assert calls["args"] == ["pass", "show", "meilisearch/admin_apikey"]


def test_command_line_api_key_is_returned_but_warned_about(capsys):
    assert config.meili_api_key("secret") == "secret"

    warning = capsys.readouterr().err
    assert "shell history" in warning
    assert "process list" in warning


def test_environment_api_key_wins_without_a_warning(monkeypatch, capsys):
    monkeypatch.setenv("MEILI_API_KEY", "from-env")

    assert config.meili_api_key() == "from-env"
    assert capsys.readouterr().err == ""
