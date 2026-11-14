"""Tests for CA-bundle handling in kb.meili.

The Meilisearch SDK calls module-level requests functions, so the only way to
configure a custom CA is through REQUESTS_CA_BUNDLE/CURL_CA_BUNDLE.
"""

from __future__ import annotations

import pytest

from kb import meili
from kb.config import ConfigError


@pytest.fixture(autouse=True)
def clear_ca_env(monkeypatch):
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)


def test_explicit_bundle_is_exported(tmp_path):
    cert = tmp_path / "ca.pem"
    cert.write_text("certificate", encoding="utf-8")

    meili.configure_ca_bundle(cert)

    assert meili.os.environ["REQUESTS_CA_BUNDLE"] == str(cert)
    assert meili.os.environ["CURL_CA_BUNDLE"] == str(cert)


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        meili.configure_ca_bundle(tmp_path / "missing.pem")


def test_unreadable_bundle_explains_the_fix(tmp_path, monkeypatch):
    cert = tmp_path / "root.crt"
    cert.write_text("certificate", encoding="utf-8")
    cert.chmod(0o600)
    monkeypatch.setattr(meili, "SYSTEM_CA_BUNDLES", ())
    monkeypatch.setattr(meili.os, "access", lambda *args: False)

    with pytest.raises(ConfigError) as excinfo:
        meili.configure_ca_bundle(cert)

    message = str(excinfo.value)
    assert "not readable" in message
    assert str(cert) in message
    assert "Copy the certificate" in message


def test_unreadable_bundle_suggests_the_system_store(tmp_path, monkeypatch):
    cert = tmp_path / "root.crt"
    cert.write_text("certificate", encoding="utf-8")
    system = tmp_path / "ca-certificates.crt"
    system.write_text("system", encoding="utf-8")

    def fake_access(path, mode):
        return str(path) != str(cert)

    monkeypatch.setattr(meili, "SYSTEM_CA_BUNDLES", (str(system),))
    monkeypatch.setattr(meili.os, "access", fake_access)

    with pytest.raises(ConfigError, match=str(system)):
        meili.configure_ca_bundle(cert)


def test_defaults_to_the_system_store(tmp_path, monkeypatch):
    system = tmp_path / "ca-certificates.crt"
    system.write_text("system", encoding="utf-8")
    monkeypatch.setattr(meili, "SYSTEM_CA_BUNDLES", (str(system),))

    meili.configure_ca_bundle(None)

    assert meili.os.environ["REQUESTS_CA_BUNDLE"] == str(system)


def test_existing_environment_override_wins(tmp_path, monkeypatch):
    cert = tmp_path / "ca.pem"
    cert.write_text("certificate", encoding="utf-8")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(cert))
    monkeypatch.setattr(meili, "SYSTEM_CA_BUNDLES", ())

    meili.configure_ca_bundle(None)

    assert meili.os.environ["REQUESTS_CA_BUNDLE"] == str(cert)
    assert meili.os.environ["CURL_CA_BUNDLE"] == str(cert)


def test_no_system_store_leaves_requests_default(monkeypatch):
    monkeypatch.setattr(meili, "SYSTEM_CA_BUNDLES", ())

    meili.configure_ca_bundle(None)

    assert "REQUESTS_CA_BUNDLE" not in meili.os.environ
    assert "CURL_CA_BUNDLE" not in meili.os.environ
