from __future__ import annotations

from datetime import datetime
import re


def now_timestamp_compact() -> str:
    """Return timestamp like YYYYMMDD_HHMMSS for folder naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}$")


def is_timestamp_compact(value: str) -> bool:
    return bool(TIMESTAMP_RE.match(value.strip()))
