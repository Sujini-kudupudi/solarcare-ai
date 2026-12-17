"""Small shared helpers: hashing, logging, JSON files, text cleanup."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_CONFIGURED = False


# ----------------------------------------------------------------------
# Hashing and text
# ----------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def safe_filename(name: str, fallback: str = "document.pdf") -> str:
    """Strip directories and unsafe characters from a user-supplied filename."""
    base = os.path.basename(name.replace("\\", "/")).strip() or fallback
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)
    base = re.sub(r"\s+", " ", base).strip(" .")
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[:120] or fallback


def estimate_tokens(text: str) -> int:
    """Cheap local token estimate (about 4 characters per token)."""
    return max(1, len(text) // 4)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def today_str() -> str:
    return datetime.now().strftime("%d %B %Y")


# ----------------------------------------------------------------------
# JSON helpers
# ----------------------------------------------------------------------
def read_json(path: str | os.PathLike[str], default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: str | os.PathLike[str], data: Any) -> None:
    """Atomic JSON write so a crash cannot leave a half-written file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ----------------------------------------------------------------------
# Logging (never log secrets)
# ----------------------------------------------------------------------
class _SecretFilter(logging.Filter):
    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        self._secrets = [s for s in secrets if s and len(s) >= 8]

    def filter(self, record: logging.LogRecord) -> bool:
        if self._secrets:
            msg = record.getMessage()
            for secret in self._secrets:
                msg = msg.replace(secret, "***REDACTED***")
            record.msg, record.args = msg, ()
        return True


def configure_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("solarcare")
    if not _CONFIGURED:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        logger.propagate = False
        _CONFIGURED = True
    logger.filters.clear()
    logger.addFilter(_SecretFilter(secrets))
    return logger


def get_logger(name: str = "solarcare") -> logging.Logger:
    return logging.getLogger(name if name.startswith("solarcare") else f"solarcare.{name}")


def redact(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret and len(secret) >= 8:
            text = text.replace(secret, "***REDACTED***")
    return text
