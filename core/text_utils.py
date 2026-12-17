"""Tiện ích xử lý và chuẩn hóa chuỗi Unicode/tiếng Việt dùng chung cho gói ``core``.

Module thuần Python (chỉ phụ thuộc ``re`` và ``unicodedata`` của thư viện chuẩn),
không phụ thuộc bất kỳ module nghiệp vụ nào để tránh import vòng.
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")


def strip_diacritics(text: str | None) -> str:
    """Bỏ dấu tiếng Việt sau khi tách Unicode NFD (``đ -> d``, ``Đ -> D``).

    Giữ nguyên chữ hoa/thường và khoảng trắng gốc. Chuỗi rỗng hoặc ``None`` trả về ``""``.
    """
    raw = str(text or "")
    if not raw or raw.isascii():
        return raw
    decomposed = unicodedata.normalize("NFD", raw)
    without_marks = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return without_marks.replace("đ", "d").replace("Đ", "D")


def fold_text(
    text: str | None,
    *,
    strip: bool = False,
    collapse_whitespace: bool = False,
) -> str:
    """Bỏ dấu tiếng Việt và chuyển ``casefold()`` để so khớp từ khóa.

    Tham số tùy chọn giữ nguyên hành vi chính xác cho từng nhóm gọi:
    - Mặc định (``strip=False, collapse_whitespace=False``): giữ nguyên khoảng trắng.
    - ``strip=True``: cắt khoảng trắng đầu/cuối (tương đương ``fold_stripped``).
    - ``collapse_whitespace=True``: gom nhiều khoảng trắng thành 1 dấu cách và cắt đầu/cuối
      (tương đương ``fold_compact``).
    """
    folded = strip_diacritics(text).casefold()
    if collapse_whitespace:
        return _WS_RE.sub(" ", folded).strip()
    if strip:
        return folded.strip()
    return folded


def fold_stripped(text: str | None) -> str:
    """Bỏ dấu + ``casefold()`` + ``strip()``."""
    return fold_text(text, strip=True)


def fold_compact(text: str | None) -> str:
    """Bỏ dấu + ``casefold()`` + gom khoảng trắng liên tiếp + ``strip()``."""
    return fold_text(text, collapse_whitespace=True)
