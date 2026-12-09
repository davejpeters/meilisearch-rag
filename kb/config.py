"""Runtime configuration and credential loading."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

DEFAULT_URL = "https://search.internal"
DEFAULT_INDEX = "knowledge_base"
DEFAULT_EMBEDDER = "openai"
DEFAULT_MODEL = "text-embedding-3-small"

DEFAULT_BATCH_SIZE = 500
DEFAULT_BATCH_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT_S = 600
DEFAULT_CLIENT_TIMEOUT_S = 30
DEFAULT_MAX_FILE_MB = 100

MANIFEST_DIRNAME = ".kb-ingest"

MEILI_PASS_ENTRY = "meilisearch/admin_apikey"
OPENAI_PASS_ENTRY = "openai/apikey"


class ConfigError(RuntimeError):
    """Raised for missing credentials or invalid configuration."""


@dataclass(frozen=True)
class Settings:
    url: str = DEFAULT_URL
    api_key: str | None = None
    ca_bundle: Path | None = None
    index: str = DEFAULT_INDEX
    manifest: Path | None = None

    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_CHUNK_OVERLAP
    batch_size: int = DEFAULT_BATCH_SIZE
    batch_bytes: int = DEFAULT_BATCH_BYTES
    timeout_s: int = DEFAULT_TIMEOUT_S
    client_timeout_s: int = DEFAULT_CLIENT_TIMEOUT_S
    max_file_mb: int = DEFAULT_MAX_FILE_MB
    encoding: str | None = None
    exclude_matter: bool = True
    excluded_headings: tuple[str, ...] = ()

    embedder: str = DEFAULT_EMBEDDER
    model: str = DEFAULT_MODEL

    @property
    def timeout_ms(self) -> int:
        return self.timeout_s * 1000

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    def manifest_path(self, root: Path) -> Path:
        if self.manifest is not None:
            return Path(self.manifest).expanduser()
        return Path(root) / MANIFEST_DIRNAME / "manifest.sqlite"

    def lock_path(self, root: Path) -> Path:
        return self.manifest_path(root).with_suffix(".lock")


def load_secret(env_var: str, pass_entry: str) -> str:
    """Read a secret from the environment, falling back to ``pass``.

    Credentials are loaded lazily (never at import time) so that commands which
    do not need a secret, and the test suite, work without one.
    """
    value = (os.environ.get(env_var) or "").strip()
    if value:
        return value

    entry = os.environ.get(f"{env_var}_PASS_ENTRY", pass_entry)
    try:
        result = subprocess.run(
            ["pass", "show", entry],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise ConfigError(
            f"{env_var} is not set and the 'pass' password manager was not found"
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        raise ConfigError(
            f"{env_var} is not set and 'pass show {entry}' failed: {detail or 'unknown error'}"
        ) from exc

    secret = result.stdout.strip()
    if not secret:
        raise ConfigError(f"'pass show {entry}' returned an empty secret")
    return secret


def meili_api_key(cli_value: str | None = None) -> str:
    if cli_value:
        print(
            "warning: --api-key is visible in shell history and the process list; "
            "prefer $MEILI_API_KEY or 'pass show meilisearch/admin_apikey'.",
            file=sys.stderr,
        )
        return cli_value
    return load_secret("MEILI_API_KEY", MEILI_PASS_ENTRY)


def openai_api_key(cli_value: str | None = None) -> str:
    if cli_value:
        print(
            "warning: passing an OpenAI key on the command line exposes it to "
            "shell history and the process list; prefer $OPENAI_API_KEY or 'pass'.",
            file=sys.stderr,
        )
        return cli_value
    return load_secret("OPENAI_API_KEY", OPENAI_PASS_ENTRY)
