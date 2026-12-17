"""Bộ phân tích Markdown gọn nhẹ cho khung chat Berry AI.

Thiết kế thuần Python (không phụ thuộc thư viện ngoài), tối ưu hiệu năng bằng
``lru_cache`` và bảo toàn nguyên vẹn tiếng Việt, đường dẫn Windows, bảng và
khối mã nguồn (Python, PowerShell, SQL, Terminal).
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ContentBlock:
    """Một đoạn nội dung đã tách trong tin nhắn (văn bản Markdown hoặc code)."""

    kind: str
    content: str
    language: str = ""
    plain: str = ""


_FENCE_OPEN_RE = re.compile(r"^\s*```([A-Za-z0-9_+#.\-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s*```\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_UL_RE = re.compile(r"^\s*[-*•]\s+(.+)$")
_OL_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$")
_HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_STRIKE_RE = re.compile(r"~~(.+?)~~")


def _format_inline(text: str) -> str:
    """Chuyển định dạng inline Markdown sang HTML an toàn (Qt RichText)."""
    if not text:
        return ""

    placeholders: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_html = (
            '<code style="background-color:#EAE2FA;color:#393449;'
            'font-family:\'Cascadia Code\',Consolas,\'Courier New\',monospace;'
            f'font-size:12px;">&nbsp;{html.escape(match.group(1))}&nbsp;</code>'
        )
        token = f"\x00CODE{len(placeholders)}\x00"
        placeholders.append(code_html)
        return token

    protected = _INLINE_CODE_RE.sub(_stash_code, text)

    def _stash_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1))
        url = html.escape(match.group(2), quote=True)
        link_html = (
            f'<a href="{url}" style="color:#6D4AE2;text-decoration:underline;">{label}</a>'
        )
        token = f"\x00CODE{len(placeholders)}\x00"
        placeholders.append(link_html)
        return token

    protected = _LINK_RE.sub(_stash_link, protected)

    escaped = html.escape(protected)

    escaped = _BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _STRIKE_RE.sub(r"<s>\1</s>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)

    for idx, snippet in enumerate(placeholders):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", snippet)
    return escaped


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _render_table(header_line: str, body_lines: list[str]) -> str:
    headers = _split_table_row(header_line)
    th_cells = "".join(
        '<th style="background-color:#EAE3FC;color:#393449;font-weight:600;'
        'padding:5px 8px;border:1px solid #DFD3F2;text-align:left;">'
        f"{_format_inline(cell)}</th>"
        for cell in headers
    )
    rows_html: list[str] = [f"<tr>{th_cells}</tr>"]
    for idx, row_line in enumerate(body_lines):
        cells = _split_table_row(row_line)
        if len(cells) < len(headers):
            cells.extend([""] * (len(headers) - len(cells)))
        bg = "#FFFFFF" if idx % 2 == 0 else "#FAF7FF"
        td_cells = "".join(
            f'<td style="background-color:{bg};color:#393449;padding:4px 8px;'
            f'border:1px solid #E9DFF7;">{_format_inline(cell)}</td>'
            for cell in cells[: len(headers)]
        )
        rows_html.append(f"<tr>{td_cells}</tr>")
    return (
        '<table cellspacing="0" cellpadding="0" '
        'style="border-collapse:collapse;margin:6px 0;font-size:12.5px;">'
        f"{''.join(rows_html)}</table>"
    )


def _markdown_lines_to_html(lines: list[str]) -> str:
    """Chuyển một đoạn dòng Markdown (không chứa fence code) sang HTML."""
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if _HR_RE.match(line):
            out.append('<hr style="border:none;border-top:1px solid #E5D9F2;margin:6px 0;">')
            i += 1
            continue

        h_match = _HEADING_RE.match(line)
        if h_match:
            level = len(h_match.group(1))
            sizes = {1: 15, 2: 14, 3: 13.5, 4: 13}
            size = sizes.get(level, 13)
            out.append(
                f'<div style="font-size:{size}px;font-weight:700;color:#393449;'
                f'margin:6px 0 3px 0;">{_format_inline(h_match.group(2).strip())}</div>'
            )
            i += 1
            continue

        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]):
            header_line = line
            i += 2
            body_lines: list[str] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                body_lines.append(lines[i])
                i += 1
            out.append(_render_table(header_line, body_lines))
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q = lines[i].strip()[1:].lstrip()
                quote_lines.append(_format_inline(q))
                i += 1
            out.append(
                '<div style="border-left:3px solid #A78BFA;padding:2px 0 2px 8px;'
                f'margin:4px 0;color:#5D5570;">{"<br>".join(quote_lines)}</div>'
            )
            continue

        if _UL_RE.match(line):
            items: list[str] = []
            while i < n:
                m = _UL_RE.match(lines[i])
                if not m:
                    break
                items.append(f'<li style="margin:2px 0;">{_format_inline(m.group(1))}</li>')
                i += 1
            out.append(f'<ul style="margin:4px 0 4px 18px;padding:0;">{"".join(items)}</ul>')
            continue

        if _OL_RE.match(line):
            items = []
            while i < n:
                m = _OL_RE.match(lines[i])
                if not m:
                    break
                items.append(f'<li style="margin:2px 0;">{_format_inline(m.group(2))}</li>')
                i += 1
            out.append(f'<ol style="margin:4px 0 4px 20px;padding:0;">{"".join(items)}</ol>')
            continue

        para_lines: list[str] = []
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if (
                not cur_s
                or _HR_RE.match(cur)
                or _HEADING_RE.match(cur)
                or cur_s.startswith(">")
                or _UL_RE.match(cur)
                or _OL_RE.match(cur)
                or ("|" in cur and i + 1 < n and _TABLE_SEP_RE.match(lines[i + 1]))
            ):
                break
            para_lines.append(_format_inline(cur))
            i += 1
        if para_lines:
            margin_top = "4px" if out else "0px"
            out.append(
                f'<div style="margin-top:{margin_top};">'
                f'{"<br>".join(para_lines)}</div>'
            )

    return "".join(out)


@lru_cache(maxsize=256)
def parse_message_blocks(text: str) -> tuple[ContentBlock, ...]:
    """Tách nội dung tin nhắn thành các khối Markdown và khối code có cache."""
    raw = str(text or "")
    if not raw.strip():
        return ()

    if (
        "```" not in raw
        and "`" not in raw
        and "**" not in raw
        and "*" not in raw
        and "#" not in raw
        and "|" not in raw
        and ">" not in raw
        and "~~" not in raw
        and "](" not in raw
        and "\n- " not in raw
        and not raw.lstrip().startswith(("- ", "1. ", "1) "))
    ):
        escaped = html.escape(raw).replace("\n", "<br>")
        return (
            ContentBlock(
                kind="markdown",
                content=f"<div>{escaped}</div>",
                plain=raw,
            ),
        )

    lines = raw.splitlines()
    blocks: list[ContentBlock] = []
    md_buf: list[str] = []
    code_buf: list[str] = []
    in_code = False
    code_lang = ""

    def _flush_md() -> None:
        if not md_buf:
            return
        plain_chunk = "\n".join(md_buf).strip()
        if plain_chunk:
            rendered = _markdown_lines_to_html(md_buf)
            if rendered:
                blocks.append(
                    ContentBlock(kind="markdown", content=rendered, plain=plain_chunk)
                )
        md_buf.clear()

    for line in lines:
        if not in_code:
            open_match = _FENCE_OPEN_RE.match(line)
            if open_match:
                _flush_md()
                in_code = True
                code_lang = (open_match.group(1) or "").strip().lower()
                code_buf = []
                continue
            md_buf.append(line)
        else:
            if _FENCE_CLOSE_RE.match(line):
                code_text = "\n".join(code_buf)
                blocks.append(
                    ContentBlock(
                        kind="code",
                        content=code_text,
                        language=code_lang or "code",
                        plain=code_text,
                    )
                )
                in_code = False
                code_lang = ""
                code_buf = []
            else:
                code_buf.append(line)

    if in_code:
        code_text = "\n".join(code_buf)
        blocks.append(
            ContentBlock(
                kind="code",
                content=code_text,
                language=code_lang or "code",
                plain=code_text,
            )
        )
    else:
        _flush_md()

    return tuple(blocks)
