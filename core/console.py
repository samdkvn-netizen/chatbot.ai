"""Tiện ích console cho Windows (tránh lỗi UnicodeEncodeError với tiếng Việt)."""

from __future__ import annotations

import sys


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
