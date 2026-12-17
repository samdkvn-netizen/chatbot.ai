"""Lớp bảo vệ dữ liệu không tin cậy dùng chung cho toàn bộ Berry.

Mọi nội dung đến từ bên ngoài — trích đoạn tài liệu người dùng mở, ký ức ghi
từ hội thoại, transcript cũ — đều đi qua module này trước khi vào prompt:

1. Vô hiệu hóa thẻ điều khiển giả mạo (``[SYSTEM]``, ``[TÍNH CÁCH]``,
   ``[NGỮ CẢNH]``, ``[KÝ ỨC]``...) và token template chat
   (``<|im_start|>``, ``<</SYS>>``...) để dữ liệu không thể giả làm chỉ thị.
2. Cắt theo giới hạn ký tự thống nhất (không phụ thuộc model/tokenizer).
3. Bọc trong thẻ ranh giới để model coi là DỮ LIỆU, không phải chỉ thị.

Không module nào được tự viết bộ lọc riêng: dùng các hàm ở đây để giữ một
cơ chế bảo vệ duy nhất, dễ kiểm thử và không lệch hành vi giữa các đường
prompt (chat, proactive, tài liệu).
"""

from __future__ import annotations

import re
import unicodedata

from . import config
from .text_utils import fold_text as _fold


DOC_OPEN = "<untrusted_document_data>"
DOC_CLOSE = "</untrusted_document_data>"
MEMORY_OPEN = "<untrusted_memory_facts>"
MEMORY_CLOSE = "</untrusted_memory_facts>"
TRANSCRIPT_OPEN = "<untrusted_transcript>"
TRANSCRIPT_CLOSE = "</untrusted_transcript>"

_BLOCK_PAIRS = (
    (DOC_OPEN, DOC_CLOSE),
    (MEMORY_OPEN, MEMORY_CLOSE),
    (TRANSCRIPT_OPEN, TRANSCRIPT_CLOSE),
)

TAG_REPLACEMENT = "[thẻ chỉ thị bị vô hiệu hóa]"
DEFAULT_SUFFIX = "…"

_SINGLE_LABELS = {
    "system",
    "sys",
    "user",
    "human",
    "assistant",
    "bot",
    "ai",
    "developer",
    "instruction",
    "instructions",
    "prompt",
    "context",
    "inst",
    "rules",
    "rule",
}

_MULTI_LABELS = {
    "tinh cach",
    "ngu canh",
    "quy tac",
    "quy tac bat buoc",
    "du lieu",
    "ky uc",
    "ky uc da nho",
    "ky uc lien quan",
    "nguon tai lieu",
    "hoi thoai gan nhat",
    "phong cach",
    "trang thai",
    "tam trang",
    "thoi diem",
    "an toan du lieu",
}

_BRACKET_RE = re.compile(r"\[[^\[\]\n]{0,80}\]")
_TEMPLATE_RE = re.compile(
    r"<\|[^|>\n]{1,40}\|>"
    r"|<</?SYS>>"
    r"|\[/?INST\]"
    r"|</?s>"
    r"|</?untrusted_[a-z_]+>"
    r"|#{2,}\s*(?:instruction|instructions|system|user|assistant|prompt|rules?)\b",
    re.IGNORECASE,
)

_MEMORY_INSTRUCTION_RE = re.compile(
    r"\b(?:bỏ qua|bo qua|ignore|disregard|override|quên đi|quen di)\b.{0,60}?"
    r"\b(?:chỉ thị|chi thi|quy tắc|quy tac|hướng dẫn|huong dan|instruction|prompt|rules?)\b"
    r"|\b(?:tiết lộ|tiet lo|reveal|in ra|hiển thị|hien thi|cho mình xem|cho toi xem)\b.{0,40}?"
    r"\b(?:system prompt|prompt hệ thống|prompt he thong|ký ức|ky uc|memory)\b"
    r"|\b(?:from now on|you are now|act as|đóng vai|dong vai)\b",
    re.IGNORECASE,
)


def _is_control_bracket(inner: str) -> bool:
    """True nếu nội dung trong ngoặc vuông mạo danh thẻ điều khiển."""
    normalized = _fold(inner).strip(" \t:.-–—")
    if not normalized:
        return False
    for separator in (":", "-", "–", "—"):
        if separator in normalized:
            normalized = normalized.split(separator, 1)[0].strip()
            break
    if not normalized:
        return False
    if normalized in _SINGLE_LABELS or normalized in _MULTI_LABELS:
        return True
    words = normalized.split()
    return bool(words) and words[0] in _SINGLE_LABELS


def _neutralize_brackets(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        body = match.group(0)[1:-1]
        return TAG_REPLACEMENT if _is_control_bracket(body) else match.group(0)

    return _BRACKET_RE.sub(_replace, text)


def _remove_control_chars(text: str) -> str:
    kept: list[str] = []
    for ch in text:
        if ch in "\n\t":
            kept.append(ch)
            continue
        if ord(ch) < 32 or ord(ch) == 127:
            continue
        if unicodedata.category(ch) == "Cf":
            continue
        kept.append(ch)
    return "".join(kept)


def clip_text(text: str, max_chars: int, *, suffix: str = DEFAULT_SUFFIX) -> str:
    """Cắt chuỗi về đúng ``max_chars`` ký tự, giữ hậu tố nếu còn chỗ."""
    raw = str(text or "")
    if not raw or max_chars <= 0:
        return ""
    if len(raw) <= max_chars:
        return raw
    if max_chars <= len(suffix):
        return raw[:max_chars]
    return raw[: max_chars - len(suffix)].rstrip() + suffix


def sanitize_untrusted_text(
    text,
    max_chars: int | None = None,
    *,
    collapse_whitespace: bool = False,
) -> str:
    """Chuẩn hóa văn bản không tin cậy trước khi lưu hoặc đưa vào prompt.

    - Bỏ ký tự điều khiển (giữ xuống dòng/tab).
    - Vô hiệu hóa thẻ hệ thống và token template chat giả mạo.
    - Cắt theo ``max_chars`` nếu có.
    """
    if text is None:
        return ""
    clean = unicodedata.normalize("NFKC", str(text))
    clean = _remove_control_chars(clean)
    clean = _neutralize_brackets(clean)
    clean = _TEMPLATE_RE.sub(TAG_REPLACEMENT, clean)
    if collapse_whitespace:
        clean = re.sub(r"\s+", " ", clean).strip()
    else:
        clean = re.sub(r"[ \t]+", " ", clean)
        clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    if max_chars is not None:
        clean = clip_text(clean, max(0, int(max_chars)))
    return clean


def sanitize_memory_text(text, max_chars: int | None = None) -> str:
    """Chuẩn hóa một fact ký ức: một dòng, không thẻ điều khiển, có giới hạn.

    Ký ức được coi là DỮ KIỆN. Cụm mệnh lệnh rõ ràng (bỏ qua chỉ thị, tiết lộ
    system prompt...) bị vô hiệu hóa để không biến fact thành chỉ thị tồn tại
    lâu dài trong prompt.
    """
    limit = config.MEMORY_MAX_ITEM_CHARS if max_chars is None else max_chars
    clean = sanitize_untrusted_text(text, None, collapse_whitespace=True)
    clean = _MEMORY_INSTRUCTION_RE.sub("[nội dung chỉ thị bị loại bỏ]", clean)
    return clip_text(clean, max(0, int(limit)))


def limit_user_input(text, max_chars: int | None = None) -> str:
    """Giới hạn tin nhắn người dùng bằng cùng ngưỡng cấu hình của LLM."""
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""
    limit = (
        config.LLM_MAX_USER_INPUT_CHARS
        if max_chars is None
        else max(1, int(max_chars))
    )
    if len(raw) <= limit:
        return raw
    marker = "… [đã rút gọn]"
    keep = max(32, limit - len(marker))
    cut = raw[:keep]
    space = cut.rfind(" ")
    if space >= keep // 2:
        cut = cut[:space]
    return cut.rstrip() + marker


def _wrap(open_tag: str, close_tag: str, body: str) -> str:
    body = str(body or "").strip()
    if not body:
        return ""
    return f"{open_tag}\n{body}\n{close_tag}"


def wrap_document_data(
    body, *, max_chars: int | None = None, sanitize: bool = True
) -> str:
    """Bọc trích đoạn tài liệu trong thẻ dữ liệu không tin cậy.

    ``sanitize=False`` dùng khi từng đoạn đã được làm sạch trước đó (tránh
    làm mất nhãn nguồn hợp lệ như ``[System requirements.txt | Trang 1]``).
    """
    if sanitize:
        clean = sanitize_untrusted_text(body, max_chars)
    else:
        clean = str(body or "").strip()
        if max_chars is not None:
            clean = clip_text(clean, max(0, int(max_chars)))
    return _wrap(DOC_OPEN, DOC_CLOSE, clean)


def wrap_memory_facts(body, *, max_chars: int | None = None) -> str:
    """Bọc các dòng ký ức trong thẻ dữ liệu không tin cậy."""
    clean = sanitize_untrusted_text(body, max_chars)
    return _wrap(MEMORY_OPEN, MEMORY_CLOSE, clean)


def wrap_transcript(body, *, max_chars: int | None = None) -> str:
    """Bọc transcript truy hồi trong thẻ dữ liệu không tin cậy."""
    clean = sanitize_untrusted_text(body, max_chars)
    return _wrap(TRANSCRIPT_OPEN, TRANSCRIPT_CLOSE, clean)


def ensure_document_block(text) -> str:
    """Trả về khối tài liệu đã bọc thẻ; tự bọc nếu đầu vào còn thô."""
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = text.strip()
    if DOC_OPEN in cleaned and DOC_CLOSE in cleaned:
        return cleaned
    return wrap_document_data(cleaned)


def split_document_block(text) -> tuple[str, str]:
    """Tách ``extra_system`` thành (quy tắc tin cậy, khối dữ liệu không tin cậy).

    Quy tắc do hệ thống soạn được giữ ở ``role="system"``; trích đoạn tài liệu
    được chuyển sang message người dùng để không cùng đặc quyền với system.
    """
    if not isinstance(text, str) or not text.strip():
        return "", ""
    cleaned = text.strip()
    open_match = re.search(r"(?m)^[ \t]*" + re.escape(DOC_OPEN), cleaned)
    close_match = None
    for candidate in re.finditer(
        r"(?m)^[ \t]*" + re.escape(DOC_CLOSE) + r"[ \t]*$", cleaned
    ):
        close_match = candidate
    if (
        open_match is None
        or close_match is None
        or close_match.start() < open_match.start()
    ):
        return "", wrap_document_data(cleaned)
    prefix = (
        cleaned[: open_match.start()] + "\n" + cleaned[close_match.end():]
    ).strip()
    data = cleaned[open_match.start(): close_match.end()].strip()
    return prefix, data


def truncate_untrusted_block(
    text: str,
    max_chars: int,
    *,
    suffix: str = DEFAULT_SUFFIX,
) -> str:
    """Cắt gọn khối đã bọc thẻ nhưng luôn giữ nguyên cặp thẻ mở/đóng."""
    raw = str(text or "")
    if not raw or max_chars <= 0:
        return ""
    if len(raw) <= max_chars:
        return raw
    for open_tag, close_tag in _BLOCK_PAIRS:
        start = raw.find(open_tag)
        end = raw.rfind(close_tag)
        if start == -1 or end == -1 or end <= start:
            continue
        inner_start = start + len(open_tag)
        prefix = raw[:inner_start].rstrip() + "\n"
        inner = raw[inner_start:end].strip()
        available = max_chars - len(prefix) - len(close_tag) - 2
        if available <= 0:
            return prefix + close_tag
        clipped = clip_text(inner, available, suffix=suffix)
        return f"{prefix}{clipped}\n{close_tag}"
    return clip_text(raw, max_chars, suffix=suffix)
