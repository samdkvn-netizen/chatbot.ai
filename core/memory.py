"""Bộ nhớ của Berry: truy hồi transcript + kho ký ức dài hạn SQLite.

Hai lớp, tách biệt rõ:

1. ``recall`` / ``format_recall`` — truy hồi từ khóa nhẹ trên *transcript*
   trong RAM (hành vi cũ, giữ nguyên để tương thích).
2. ``remember`` / ``forget`` / ``recall_memories`` — kho *fact* bền vững trong
   cùng ``data/berry.db`` (bảng ``memories``). Không tạo database thứ hai,
   không gọi LLM, không dùng vector store.

Phân loại ký ức do Python quyết định bằng regex/token, không phó mặc model.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta
from enum import Enum
import threading
import time

from . import config, db
from . import untrusted as guard
from .text_utils import strip_diacritics as _strip_diacritics

log = logging.getLogger(__name__)


class MemoryTier(str, Enum):
    """5 tầng ký ức của Berry."""

    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EPISODIC = "episodic"
    PREFERENCE = "preference"
    TASK = "task"


_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # API key / token dạng phổ biến.
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|"
        r"AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})\b"
    ),
    # Mật khẩu/PIN/khóa bí mật: bắt buộc có từ khóa + dấu phân cách rõ ràng
    # ("là", "is", ":", "="). Cho phép câu dẫn dài nhưng loại câu hỏi
    # ("mật khẩu là gì", "mật khẩu nào") để không chặn nhầm.
    re.compile(
        r"\b(?:mat khau|password|passwd|passcode|ma pin|secret key|"
        r"api key|private key|access token|token)\b"
        r"[^\n]{0,60}?(?:\bla\b|\bis\b|:|=)\s*"
        r"(?!gi\b|nao\b|bao nhieu\b|khong\b|chua\b)\S+",
        re.IGNORECASE,
    ),
    # OTP: từ khóa + 4-8 chữ số.
    re.compile(r"\b(?:otp|ma otp)\b[^\n]{0,20}?\b\d{4,8}\b", re.IGNORECASE),
    # CCCD/CMND/căn cước/chứng minh nhân dân: từ khóa + đúng 9 hoặc 12 số.
    # Số điện thoại 10-11 số không khớp vì yêu cầu word-boundary hai đầu.
    re.compile(
        r"\b(?:cccd|cmnd|can cuoc|can cuoc cong dan|"
        r"chung minh nhan dan|chung minh thu)\b[^\n]{0,20}?"
        r"\b(?:\d{9}|\d{12})\b",
        re.IGNORECASE,
    ),
    # Hộ chiếu: từ khóa + 7-9 chữ số (có thể 1-2 chữ cái đầu, ví dụ B1234567
    # hoặc AB1234567). Không khớp dãy số trần không kèm từ khóa.
    re.compile(
        r"\b(?:ho chieu|passport)\b[^\n]{0,20}?\b[A-Z]{1,2}\d{7,9}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ho chieu|passport)\b[^\n]{0,20}?\b\d{7,9}\b",
        re.IGNORECASE,
    ),
    # Số tài khoản / số thẻ: từ khóa ngân hàng/thẻ + 9-19 số.
    re.compile(
        r"\b(?:so tai khoan|stk|tai khoan ngan hang|so the|"
        r"the tin dung|the atm|the ghi no)\b[^\n]{0,25}?\b\d{9,19}\b",
        re.IGNORECASE,
    ),
    # Số thẻ 16 số nhóm 4-4-4-4 với dấu cách/gạch nối nhất quán.
    re.compile(r"\b\d{4}([ -])\d{4}\1\d{4}\1\d{4}\b"),
    # 16 số liền chỉ bị coi là thẻ khi có từ khóa thẻ đi kèm, tránh chặn
    # nhầm mã số thông thường 16 chữ số.
    re.compile(
        r"\b(?:the|card|visa|mastercard)\b[^\n]{0,20}?\b\d{16}\b",
        re.IGNORECASE,
    ),
)


def is_sensitive_content(text: str) -> bool:
    """True nếu nội dung có dấu hiệu chứa mật khẩu, khóa API, mã thẻ hoặc OTP."""
    if not text or not isinstance(text, str):
        return False
    raw = text.strip()
    folded = _strip_diacritics(raw)
    for pat in _SENSITIVE_PATTERNS:
        if pat.search(raw) or pat.search(folded):
            return True
    return False


_RECALL_CACHE_LOCK = threading.Lock()
_RECALL_CACHE: dict[tuple, tuple[float, list[dict]]] = {}
_RECALL_CACHE_GEN = 0
_RECALL_CACHE_TTL = 5.0

_INIT_LOCK = threading.RLock()
_INIT_DONE: dict[str, tuple[int, int]] = {}


def reset_init_cache(db_path=None) -> None:
    """Xóa cache schema và recall (gọi khi restore DB hoặc phát hiện DB bị thay thế)."""
    with _INIT_LOCK:
        if db_path is None:
            _INIT_DONE.clear()
        else:
            _INIT_DONE.pop(str(db.resolve_db_path(db_path)), None)
    _invalidate_recall_cache(db_path)


db.register_restore_hook(reset_init_cache)


def _db_file_sig(path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_ino), int(st.st_ctime_ns))
    except OSError:
        return None


def _invalidate_recall_cache(db_path=None) -> None:
    global _RECALL_CACHE_GEN
    with _RECALL_CACHE_LOCK:
        _RECALL_CACHE_GEN += 1
        if db_path is None:
            _RECALL_CACHE.clear()
        else:
            key_path = str(db.resolve_db_path(db_path))
            for k in list(_RECALL_CACHE):
                if k[0] == key_path:
                    _RECALL_CACHE.pop(k, None)


def tier_for_kind(kind: str | None) -> str:
    """Ánh xạ loại ``kind`` sang một trong 5 tầng ``MemoryTier``."""
    k = str(kind or "").strip().lower()
    if k == "preference":
        return MemoryTier.PREFERENCE.value
    if k == "task":
        return MemoryTier.TASK.value
    if k == "event":
        return MemoryTier.EPISODIC.value
    if k in ("temporary", "emotion"):
        return MemoryTier.SHORT_TERM.value
    return MemoryTier.LONG_TERM.value


def classify_memory_tier(text: str, kind: str | None = None) -> str:
    """Phân loại tầng ký ức từ nội dung và ``kind``."""
    resolved_kind = kind or classify_memory(text)
    return tier_for_kind(resolved_kind)

_WORD_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)

_STOPWORDS = {
    "la", "là", "va", "và", "cua", "của", "co", "có", "khong", "không",
    "thi", "thì", "ma", "mà", "cho", "voi", "với", "nhu", "như", "the",
    "thế", "nay", "này", "do", "đó", "khi", "được", "duoc", "minh", "mình",
    "ban", "bạn", "toi", "tôi", "mot", "một", "nhung", "những", "cac", "các",
    "roi", "rồi", "nhe", "nhé", "a", "à", "ạ", "vay", "vậy", "gi", "gì",
    "o", "ở", "ra", "vao", "vào", "de", "để", "hay", "hoac", "hoặc",
}


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    folded = _strip_diacritics(str(text)).casefold()
    words = _WORD_RE.findall(folded)
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def _match_tokens(text: str) -> set[str]:
    """Token dùng để so khớp xóa ký ức; giữ cả từ 2 ký tự (cà phê, tên...)."""
    if not text:
        return set()
    folded = _strip_diacritics(str(text)).casefold()
    words = _WORD_RE.findall(folded)
    return {w for w in words if len(w) >= 2 and w not in _STOPWORDS}


def recall(
    history: list[dict],
    query: str,
    *,
    limit: int = 3,
    recent_turns: int = 20,
) -> list[dict]:
    """Trả về các lượt cũ liên quan nhất tới ``query``.

    Bỏ qua ``recent_turns`` lượt gần nhất vì chúng đã nằm trong ngữ cảnh
    hội thoại thông thường. Kết quả là bản sao, không sửa lịch sử gốc.
    """
    if not history or not query:
        return []
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    recent = min(len(history), max(0, int(recent_turns)))
    older = history[: len(history) - recent] if recent else list(history)
    if not older:
        return []

    scored: list[tuple[float, int, dict]] = []
    for index, turn in enumerate(older):
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        overlap = query_tokens & _tokens(content)
        if not overlap:
            continue
        length_penalty = 1.0 + math.log1p(len(content) / 200.0)
        score = (len(overlap) ** 2) / length_penalty
        scored.append((score, index, turn))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    results: list[dict] = []
    seen: set[str] = set()
    for _, _, turn in scored:
        content = str(turn.get("content") or "").strip()
        key = content.casefold()
        if key in seen:
            continue
        seen.add(key)
        results.append({"role": turn.get("role"), "content": content})
        if len(results) >= max(1, int(limit)):
            break
    return results


MAX_MEMORY_ITEM_CHARS = config.MEMORY_MAX_ITEM_CHARS
MAX_RECALL_ITEM_CHARS = 200


def _clip_memory_text(text: str, max_chars: int) -> str:
    """Rút gọn + làm sạch chuỗi bộ nhớ qua lớp bảo vệ dùng chung.

    SEC-03: nội dung ký ức bị vô hiệu hóa thẻ điều khiển giả mạo
    (``[SYSTEM]``, ``[KÝ ỨC]``...) trước khi lưu hoặc đưa lại vào prompt.
    """
    return guard.sanitize_memory_text(text, max_chars)


def _normalize_content_key(text: str) -> str:
    """Khóa chuẩn hóa chính xác để chống ghi trùng.

    Chỉ coi là trùng khi nội dung khớp chính xác sau khi gom khoảng trắng, bỏ
    dấu câu cuối câu và casefold; giữ nguyên dấu tiếng Việt để không gộp nhầm
    hai ký ức khác nghĩa.
    """
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    collapsed = collapsed.rstrip(" .!?;,")
    return collapsed.casefold()


def format_recall(items: list[dict], max_chars: int = 700) -> str:
    """Định dạng ký ức truy hồi cho prompt, giới hạn độ dài nghiêm ngặt."""
    if not items or max_chars <= 0:
        return ""
    lines: list[str] = []
    total = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        content = _clip_memory_text(item.get("content") or "", MAX_RECALL_ITEM_CHARS)
        if not content:
            continue
        who = "Bạn" if item.get("role") == "user" else "Berry"
        line = f"- {who}: {content}"
        sep = 1 if lines else 0
        if total + sep + len(line) > max_chars:
            remaining = max_chars - total - sep
            prefix = f"- {who}: "
            if remaining > len(prefix) + 16:
                clipped = _clip_memory_text(content, remaining - len(prefix))
                if clipped:
                    lines.append(prefix + clipped)
            break
        lines.append(line)
        total += sep + len(line)
    return "\n".join(lines)



MEMORY_VERSION = 3

MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT DEFAULT 'fact',
    tier TEXT NOT NULL DEFAULT 'long_term',
    subject TEXT DEFAULT '',
    content TEXT NOT NULL,
    content_norm TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    source TEXT DEFAULT 'explicit',
    confidence REAL DEFAULT 1.0,
    active INTEGER DEFAULT 1,
    pinned INTEGER NOT NULL DEFAULT 0
)
"""

STABLE_KINDS = {
    "identity_name",
    "birthday",
    "location",
    "preference",
    "study",
    "work",
    "project",
    "goal",
    "explicit",
}

TEMPORARY_KINDS = {"temporary", "event", "task", "emotion"}

KIND_LABELS = {
    "identity_name": "thông tin cá nhân",
    "birthday": "sinh nhật",
    "location": "nơi ở",
    "preference": "sở thích",
    "study": "việc học",
    "work": "công việc",
    "project": "dự án",
    "goal": "mục tiêu",
    "event": "sự kiện",
    "task": "nhiệm vụ",
    "temporary": "thông tin tạm thời",
    "explicit": "ghi nhớ",
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect(db_path=None):
    """Mở kết nối SQLite dùng chung cấu hình từ ``core.db``."""
    return db.connect(db_path)


def _needs_backup_before_migration(db_path) -> bool:
    path = db.resolve_db_path(db_path)
    if str(path) == ":memory:" or not path.is_file():
        return False
    try:
        with db.managed_connection(path) as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='memories'"
            ).fetchone()
            if not tbl:
                return False
            version = int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)
            if version >= MEMORY_VERSION:
                return False
            cnt = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] or 0)
            return cnt > 0
    except sqlite3.Error:
        return False


def init_memory_db(db_path=None, *, force: bool = False) -> None:
    """Tạo và nâng cấp bảng ``memories`` an toàn, thread-safe, không xóa dữ liệu cũ."""
    if not config.MEMORY_DB_ENABLED:
        return
    resolved = db.resolve_db_path(db_path)
    key_str = str(resolved)
    if not force and key_str != ":memory:":
        sig = _db_file_sig(resolved)
        if sig is not None:
            with _INIT_LOCK:
                if _INIT_DONE.get(key_str) == sig:
                    return

    with _INIT_LOCK:
        if not force and key_str != ":memory:":
            sig = _db_file_sig(resolved)
            if sig is not None and _INIT_DONE.get(key_str) == sig:
                return
        if _needs_backup_before_migration(db_path):
            try:
                backup_file = db.backup_db(db_path)
                log.info("Đã tạo bản sao lưu trước migration memory: %s", backup_file)
            except Exception:
                log.warning("Không thể tạo bản sao lưu trước migration memory", exc_info=True)

        try:
            with db.write_transaction(db_path) as conn:
                conn.execute(MEMORY_SCHEMA)

                existing_cols = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(memories)").fetchall()
                }
                if "pinned" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE memories ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0"
                    )
                if "content_norm" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE memories ADD COLUMN content_norm TEXT NOT NULL DEFAULT ''"
                    )
                if "tier" not in existing_cols:
                    conn.execute(
                        "ALTER TABLE memories ADD COLUMN tier TEXT NOT NULL DEFAULT 'long_term'"
                    )
                    tier_rows = conn.execute(
                        "SELECT id, kind FROM memories"
                    ).fetchall()
                    for row in tier_rows:
                        conn.execute(
                            "UPDATE memories SET tier = ? WHERE id = ?",
                            (tier_for_kind(str(row["kind"] or "")), int(row["id"])),
                        )

                missing_norm = conn.execute(
                    "SELECT id, content FROM memories WHERE content_norm = '' OR content_norm IS NULL"
                ).fetchall()
                for row in missing_norm:
                    norm_val = _normalize_content_key(str(row["content"] or ""))
                    conn.execute(
                        "UPDATE memories SET content_norm = ? WHERE id = ?",
                        (norm_val, int(row["id"])),
                    )

                dup_groups = conn.execute(
                    """
                    SELECT subject, content_norm, MAX(id) AS keep_id, MAX(pinned) AS any_pinned
                    FROM memories
                    WHERE active = 1
                    GROUP BY subject, content_norm
                    HAVING COUNT(*) > 1
                    """
                ).fetchall()
                now = _now_iso()
                for grp in dup_groups:
                    keep_id = int(grp["keep_id"])
                    if int(grp["any_pinned"] or 0):
                        conn.execute(
                            "UPDATE memories SET pinned = 1 WHERE id = ?",
                            (keep_id,),
                        )
                    conn.execute(
                        """
                        UPDATE memories
                        SET active = 0, updated_at = ?
                        WHERE active = 1
                          AND subject = ?
                          AND content_norm = ?
                          AND id <> ?
                        """,
                        (now, str(grp["subject"] or ""), str(grp["content_norm"] or ""), keep_id),
                    )

                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_subject "
                    "ON memories(subject, active)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_active "
                    "ON memories(active, updated_at)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_tier "
                    "ON memories(tier, active)"
                )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_memories_active_dedup "
                    "ON memories(subject, content_norm) WHERE active = 1"
                )

                version = int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)
                if version < MEMORY_VERSION:
                    conn.execute(f"PRAGMA user_version = {MEMORY_VERSION}")

                mig_tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='berry_migrations'"
                ).fetchone()
                if mig_tbl:
                    conn.execute(
                        "INSERT OR IGNORE INTO berry_migrations(version, applied_at) VALUES (?, ?)",
                        (MEMORY_VERSION, now),
                    )
            if key_str != ":memory:":
                sig = _db_file_sig(resolved)
                if sig is not None:
                    _INIT_DONE[key_str] = sig
        except sqlite3.Error:
            log.exception("Không tạo/nâng cấp được bảng memories")


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """Chuẩn hóa không dấu + casefold, kèm bản đồ chỉ số về chuỗi gốc.

    ``index_map[i]`` là vị trí ký tự gốc tạo ra ký tự chuẩn hóa thứ ``i``.
    Dùng để trích lại nội dung CÓ DẤU sau khi khớp mẫu không dấu.
    """
    chars: list[str] = []
    index_map: list[int] = []
    for index, char in enumerate(text):
        decomposed = unicodedata.normalize("NFD", char)
        for piece in decomposed:
            if unicodedata.category(piece) == "Mn":
                continue
            piece = piece.replace("đ", "d").replace("Đ", "D")
            folded = piece.casefold()
            for folded_char in folded:
                chars.append(folded_char)
                index_map.append(index)
    return "".join(chars), index_map


def _slice_original(text: str, index_map: list[int], start: int) -> str:
    if not index_map:
        return ""
    if start >= len(index_map):
        return ""
    return text[index_map[start]:].strip(" \t\r\n:,-–—.")


def _subject_tokens(text: str) -> list[str]:
    """Token dùng cho khóa subject; giữ từ ngắn để phân biệt tốt hơn."""
    words = [w.casefold() for w in _WORD_RE.findall(str(text or ""))]
    drop = _STOPWORDS | {
        "uong", "ăn", "an", "choi", "chơi", "xem", "di", "đi", "hoc", "học",
        "lam", "làm", "rat", "rất", "kha", "khá", "cung", "cũng",
    }
    return [w for w in words if w not in drop and len(w) >= 2]


def classify_memory(text: str) -> str:
    """Phân loại ký ức bằng regex/token. Không gọi LLM."""
    normalized, _ = _norm_with_map(text or "")
    normalized = normalized.strip()
    if not normalized:
        return "explicit"
    checks = [
        ("identity_name", r"\b(?:ten|ten minh|minh ten)\b"),
        ("birthday", r"\bsinh nhat\b"),
        ("goal", r"\b(?:muc tieu|du dinh|mong muon|uoc mo)\b"),
        ("project", r"\b(?:du an|project)\b"),
        ("study", r"\b(?:hoc|on thi|mon hoc)\b"),
        ("work", r"\b(?:cong viec|di lam|lam viec|lam o|lam tai|lam cho)\b"),
        ("preference", r"\b(?:thich|ghet|me|ua|khong thich)\b"),
        ("temporary", r"\b(?:hom nay|bay gio|luc nay|dang buon|dang met)\b"),
        ("event", r"\b(?:ngay mai|tuan sau|thang sau|lich hen)\b"),
        ("task", r"\b(?:can lam|phai lam|nhiem vu)\b"),
        # Location đặt SAU các loại cụ thể để "học ở…", "làm ở…", "thích… ở…"
        # không bị nhận nhầm. Chỉ nhận khi có cụm vị trí rõ ràng, không dùng
        # token trần "o" (vốn khớp gần như mọi câu tiếng Việt có "ở").
        (
            "location",
            r"\b(?:minh|toi|tui|em|anh|chi)\s+(?:dang\s+)?(?:o|song)\b"
            r"|^(?:o|song)\b"
            r"|\b(?:song o|o tai|dia chi|hien dang o|hien o|cho o)\b",
        ),
    ]
    for kind, pattern in checks:
        if re.search(pattern, normalized):
            if kind == "temporary" and re.search(r"\b(?:thich|ghet|ten|sinh nhat)\b", normalized):
                continue
            return kind
    return "explicit"


def _extract_subject(kind: str, content: str) -> str:
    normalized, _ = _norm_with_map(content or "")
    normalized = normalized.strip()
    if kind == "identity_name":
        return "ten"
    if kind == "birthday":
        return "sinh_nhat"
    if kind == "location":
        return "noi_o"
    if kind == "study":
        return "hoc"
    if kind == "work":
        return "cong_viec"
    if kind == "project":
        return "du_an"
    if kind == "goal":
        return "muc_tieu"
    if kind == "preference":
        match = re.search(
            r"(?:khong thich|thich|ghet|me|ua)\s+(.+)", normalized
        )
        object_text = match.group(1) if match else normalized
        tokens = _subject_tokens(object_text)[:4]
        return "so_thich:" + "_".join(tokens)
    if kind in ("event", "task"):
        tokens = _subject_tokens(normalized)[:4]
        return f"{kind}:" + "_".join(tokens)
    tokens = _subject_tokens(normalized)[:4]
    return "fact:" + "_".join(tokens) if tokens else ""


def remember(
    content: str,
    *,
    kind: str | None = None,
    tier: str | None = None,
    subject: str | None = None,
    source: str = "explicit",
    confidence: float = 1.0,
    pinned: bool = False,
    db_path=None,
) -> int:
    """Lưu một fact có chống trùng lặp, chặn dữ liệu nhạy cảm và xử lý mâu thuẫn.

    - Từ chối lưu mật khẩu/API key/số thẻ/OTP.
    - Nếu đã tồn tại bản ghi ``active=1`` cùng ``(subject, content_norm)``:
      cập nhật ``updated_at``/``confidence``/``source``/``pinned``/``tier`` và trả về
      ``id`` hiện có thay vì tạo bản sao.
    - Nếu cùng ``subject`` nhưng khác nội dung: đánh dấu bản ghi cũ
      ``active=0`` (không xóa dữ liệu lịch sử). Ký ức được ghim (``pinned=1``)
      không bị ghi đè bởi suy luận tự động (``source != 'explicit'``).
    """
    if not config.MEMORY_DB_ENABLED:
        return 0
    if is_sensitive_content(content):
        log.info("Từ chối lưu ký ức vì phát hiện dữ liệu nhạy cảm (mật khẩu/khóa/thẻ).")
        return 0
    content = _clip_memory_text(content, MAX_MEMORY_ITEM_CHARS)
    if not content:
        return 0
    kind = kind or classify_memory(content)
    resolved_tier = (
        tier.value
        if isinstance(tier, MemoryTier)
        else (str(tier).strip().lower() if tier else tier_for_kind(kind))
    )
    if resolved_tier not in {t.value for t in MemoryTier}:
        resolved_tier = tier_for_kind(kind)
    subject = subject if subject is not None else _extract_subject(kind, content)
    content_norm = _normalize_content_key(content)
    if not content_norm:
        return 0
    init_memory_db(db_path)
    now = _now_iso()
    conf = max(0.0, min(1.0, float(confidence)))
    pin_flag = 1 if pinned else 0

    mutated = False
    result_id = 0
    try:
        with db.write_transaction(db_path) as conn:
            existing = conn.execute(
                """
                SELECT id, source, confidence, pinned
                FROM memories
                WHERE active = 1 AND subject = ? AND content_norm = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (subject, content_norm),
            ).fetchone()
            if existing is not None:
                existing_id = int(existing["id"])
                new_source = (
                    "explicit"
                    if source == "explicit" or str(existing["source"] or "") == "explicit"
                    else source
                )
                new_conf = max(float(existing["confidence"] or 0.0), conf)
                new_pinned = 1 if (pin_flag or int(existing["pinned"] or 0)) else 0
                conn.execute(
                    """
                    UPDATE memories
                    SET updated_at = ?, source = ?, confidence = ?, pinned = ?, tier = ?
                    WHERE id = ?
                    """,
                    (now, new_source, new_conf, new_pinned, resolved_tier, existing_id),
                )
                mutated = True
                result_id = existing_id
            else:
                skip_insert = False
                if subject:
                    if source != "explicit":
                        pinned_row = conn.execute(
                            """
                            SELECT id FROM memories
                            WHERE active = 1 AND subject = ? AND pinned = 1
                            ORDER BY id DESC LIMIT 1
                            """,
                            (subject,),
                        ).fetchone()
                        if pinned_row is not None:
                            result_id = int(pinned_row["id"])
                            skip_insert = True
                    if not skip_insert:
                        conn.execute(
                            """
                            UPDATE memories
                            SET active = 0, updated_at = ?
                            WHERE active = 1
                              AND subject = ?
                              AND content_norm <> ?
                              AND (pinned = 0 OR ? = 'explicit')
                            """,
                            (now, subject, content_norm, source),
                        )

                if not skip_insert:
                    try:
                        cursor = conn.execute(
                            """
                            INSERT INTO memories
                            (kind, tier, subject, content, content_norm, created_at, updated_at,
                             source, confidence, active, pinned)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                            """,
                            (
                                kind,
                                resolved_tier,
                                subject,
                                content,
                                content_norm,
                                now,
                                now,
                                source,
                                conf,
                                pin_flag,
                            ),
                        )
                        mutated = True
                        result_id = int(cursor.lastrowid or 0)
                    except sqlite3.IntegrityError:
                        dup = conn.execute(
                            """
                            SELECT id FROM memories
                            WHERE active = 1 AND subject = ? AND content_norm = ?
                            ORDER BY id DESC LIMIT 1
                            """,
                            (subject, content_norm),
                        ).fetchone()
                        if dup is not None:
                            dup_id = int(dup["id"])
                            conn.execute(
                                "UPDATE memories SET updated_at = ? WHERE id = ?",
                                (now, dup_id),
                            )
                            mutated = True
                            result_id = dup_id
                        else:
                            raise
        if mutated:
            _invalidate_recall_cache(db_path)
        return result_id
    except sqlite3.Error:
        log.exception("Không lưu được ký ức")
        return 0


def detect_conflicts(
    content: str,
    *,
    kind: str | None = None,
    subject: str | None = None,
    db_path=None,
) -> list[dict]:
    """Phát hiện ký ức đang hoạt động có cùng ``subject`` nhưng khác nội dung."""
    if not config.MEMORY_DB_ENABLED:
        return []
    clean = _clip_memory_text(content, MAX_MEMORY_ITEM_CHARS)
    if not clean:
        return []
    resolved_kind = kind or classify_memory(clean)
    resolved_subject = (
        subject if subject is not None else _extract_subject(resolved_kind, clean)
    )
    if not resolved_subject:
        return []
    content_norm = _normalize_content_key(clean)
    init_memory_db(db_path)
    try:
        with db.managed_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, kind, tier, subject, content, created_at, updated_at,
                       source, confidence, pinned
                FROM memories
                WHERE active = 1 AND subject = ? AND content_norm <> ?
                ORDER BY pinned DESC, updated_at DESC
                """,
                (resolved_subject, content_norm),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        log.exception("Không kiểm tra được mâu thuẫn ký ức")
        return []


def update_memory(
    memory_id: int,
    content: str,
    *,
    confidence: float | None = None,
    pinned: bool | None = None,
    db_path=None,
) -> bool:
    """Cập nhật nội dung một ký ức hiện có theo ``id``, chống dữ liệu nhạy cảm và trùng lặp."""
    if not config.MEMORY_DB_ENABLED:
        return False
    if is_sensitive_content(content):
        log.info("Từ chối cập nhật ký ức vì phát hiện dữ liệu nhạy cảm (mật khẩu/khóa/thẻ).")
        return False
    clean = _clip_memory_text(content, MAX_MEMORY_ITEM_CHARS)
    if not clean:
        return False
    content_norm = _normalize_content_key(clean)
    if not content_norm:
        return False
    new_kind = classify_memory(clean)
    new_tier = tier_for_kind(new_kind)
    recomputed_subject = _extract_subject(new_kind, clean)
    init_memory_db(db_path)
    now = _now_iso()
    try:
        with db.write_transaction(db_path) as conn:
            row = conn.execute(
                "SELECT id, kind, tier, subject, confidence, pinned, active FROM memories WHERE id = ?",
                (int(memory_id),),
            ).fetchone()
            if row is None:
                return False
            subject = recomputed_subject or str(row["subject"] or "")
            new_conf = (
                max(0.0, min(1.0, float(confidence)))
                if confidence is not None
                else float(row["confidence"] or 1.0)
            )
            new_pin = (1 if pinned else 0) if pinned is not None else int(row["pinned"] or 0)
            if int(row["active"] or 0) == 1:
                conflict = conn.execute(
                    """
                    SELECT id, pinned FROM memories
                    WHERE active = 1 AND subject = ? AND content_norm = ? AND id <> ?
                    LIMIT 1
                    """,
                    (subject, content_norm, int(memory_id)),
                ).fetchone()
                if conflict is not None:
                    if int(conflict["pinned"] or 0):
                        new_pin = 1
                    conn.execute(
                        "UPDATE memories SET active = 0, updated_at = ? WHERE id = ?",
                        (now, int(conflict["id"])),
                    )
            conn.execute(
                """
                UPDATE memories
                SET kind = ?, tier = ?, subject = ?, content = ?, content_norm = ?,
                    updated_at = ?, confidence = ?, pinned = ?
                WHERE id = ?
                """,
                (
                    new_kind,
                    new_tier,
                    subject,
                    clean,
                    content_norm,
                    now,
                    new_conf,
                    new_pin,
                    int(memory_id),
                ),
            )
        _invalidate_recall_cache(db_path)
        return True
    except sqlite3.Error:
        log.exception("Không cập nhật được ký ức id=%s", memory_id)
        return False


def pin_memory(memory_id: int, pinned: bool = True, *, db_path=None) -> bool:
    """Ghim hoặc bỏ ghim một ký ức để bảo vệ khỏi tự động dọn/ghi đè."""
    if not config.MEMORY_DB_ENABLED:
        return False
    init_memory_db(db_path)
    now = _now_iso()
    try:
        with db.write_transaction(db_path) as conn:
            cur = conn.execute(
                "UPDATE memories SET pinned = ?, updated_at = ? WHERE id = ?",
                (1 if pinned else 0, now, int(memory_id)),
            )
            changed = int(cur.rowcount or 0) > 0
        if changed:
            _invalidate_recall_cache(db_path)
        return changed
    except sqlite3.Error:
        log.exception("Không cập nhật được trạng thái ghim cho ký ức id=%s", memory_id)
        return False


def prune_old_memories(
    *,
    max_age_days: int = 90,
    now: datetime | None = None,
    db_path=None,
) -> int:
    """Vô hiệu hóa mềm các ký ức tạm thời quá hạn; luôn bảo toàn ký ức đã ghim và ký ức ổn định."""
    if not config.MEMORY_DB_ENABLED or int(max_age_days) <= 0:
        return 0
    init_memory_db(db_path)
    ref_now = now or datetime.now()
    cutoff_iso = (ref_now - timedelta(days=int(max_age_days))).isoformat(timespec="seconds")
    now_iso = ref_now.isoformat(timespec="seconds")
    temp_kinds = tuple(sorted(TEMPORARY_KINDS))
    placeholders = ",".join("?" for _ in temp_kinds)
    try:
        with db.write_transaction(db_path) as conn:
            cur = conn.execute(
                f"""
                UPDATE memories
                SET active = 0, updated_at = ?
                WHERE active = 1
                  AND pinned = 0
                  AND kind IN ({placeholders})
                  AND updated_at < ?
                """,
                (now_iso, *temp_kinds, cutoff_iso),
            )
            count = int(cur.rowcount or 0)
        if count > 0:
            _invalidate_recall_cache(db_path)
        return count
    except sqlite3.Error:
        log.exception("Không dọn được ký ức tạm thời quá hạn")
        return 0


def purge_forgotten_memories(*, confirm: bool = False, db_path=None) -> int:
    """Xóa vĩnh viễn các bản ghi ký ức đã bị đánh dấu ``active = 0``.

    An toàn:
    - Bắt buộc truyền ``confirm=True`` (không bao giờ tự chạy khi khởi động).
    - CHỈ xóa dòng ``active = 0``; tuyệt đối không chạm bản ghi ``active = 1``
      hay các bảng khác.
    - KHÔNG tự động xóa file backup trong ``data/backups/`` và KHÔNG tự chạy
      ``VACUUM`` trên database production.

    Lưu ý quyền riêng tư: Xóa dòng trong bảng SQLite không tự động xóa dữ liệu
    cũ còn lưu trong các bản sao lưu trước đó (``data/backups/*.db``), khung WAL
    chưa checkpoint hoặc trang trống (freelist) cho tới khi người dùng chủ động
    dọn backup / chạy ``VACUUM``.
    """
    if not config.MEMORY_DB_ENABLED or not confirm:
        return 0
    init_memory_db(db_path)
    try:
        with db.write_transaction(db_path) as conn:
            cur = conn.execute("DELETE FROM memories WHERE active = 0")
            count = int(cur.rowcount or 0)
        if count > 0:
            _invalidate_recall_cache(db_path)
        return count
    except sqlite3.Error:
        log.exception("Không thể xóa vĩnh viễn các ký ức đã quên")
        return 0


def forget(
    target: str | None = None,
    *,
    subject: str | None = None,
    force: bool = False,
    db_path=None,
) -> int:
    """Vô hiệu hóa ký ức khớp ``target``/``subject``. Trả về số bản ghi.

    An toàn:
    - Nếu không có tiêu chí hoặc không khớp gì, KHÔNG xóa gì cả.
    - Ký ức được ghim (``pinned=1``) được bảo toàn trừ khi ``force=True``.
    """
    if not config.MEMORY_DB_ENABLED:
        return 0
    if not target and not subject:
        return 0
    init_memory_db(db_path)
    now = _now_iso()
    pin_clause = "" if force else " AND pinned = 0"
    try:
        count = 0
        with db.write_transaction(db_path) as conn:
            if subject:
                cursor = conn.execute(
                    f"UPDATE memories SET active = 0, updated_at = ? "
                    f"WHERE active = 1 AND subject = ?{pin_clause}",
                    (now, subject),
                )
                count = int(cursor.rowcount or 0)
            else:
                rows = conn.execute(
                    f"SELECT id, subject, content FROM memories WHERE active = 1{pin_clause}"
                ).fetchall()
                target_tokens = _match_tokens(target or "")
                normalized_target, _ = _norm_with_map(target or "")
                normalized_target = re.sub(r"\s+", " ", normalized_target).strip()
                matched: list[int] = []
                for row in rows:
                    row_subject = str(row["subject"] or "")
                    row_content = str(row["content"] or "")
                    normalized_content, _ = _norm_with_map(row_content)
                    normalized_content = re.sub(r"\s+", " ", normalized_content).strip()
                    if (
                        normalized_target
                        and normalized_target in normalized_content
                    ):
                        matched.append(int(row["id"]))
                        continue
                    if row_subject and normalized_target and (
                        row_subject in normalized_target
                        or _strip_diacritics(row_subject).replace("_", " ")
                        in normalized_target
                    ):
                        matched.append(int(row["id"]))
                        continue
                    if (
                        target_tokens
                        and target_tokens <= _match_tokens(row_content)
                    ):
                        matched.append(int(row["id"]))
                if matched:
                    placeholders = ",".join("?" for _ in matched)
                    cursor = conn.execute(
                        f"UPDATE memories SET active = 0, updated_at = ? "
                        f"WHERE id IN ({placeholders}){pin_clause}",
                        (now, *matched),
                    )
                    count = int(cursor.rowcount or 0)
        if count > 0:
            _invalidate_recall_cache(db_path)
        return count
    except sqlite3.Error:
        log.exception("Không quên được ký ức")
        return 0


def list_memories(
    *,
    active_only: bool = True,
    tier: str | None = None,
    limit: int = 50,
    db_path=None,
) -> list[dict]:
    """Liệt kê ký ức (mới nhất trước), có thể lọc theo tầng ``tier``."""
    if not config.MEMORY_DB_ENABLED:
        return []
    t_val = (
        tier.value
        if isinstance(tier, MemoryTier)
        else (str(tier).strip().lower() if tier else "")
    )
    eff_limit = max(1, int(limit))
    resolved_path = db.resolve_db_path(db_path)
    try:
        _st = resolved_path.stat()
        file_sig = (int(_st.st_ino), int(_st.st_mtime_ns), int(_st.st_size))
    except OSError:
        file_sig = None
    cache_key = (str(resolved_path), "list", bool(active_only), t_val, eff_limit, file_sig)
    now_mono = time.monotonic()
    with _RECALL_CACHE_LOCK:
        gen = _RECALL_CACHE_GEN
        cached = _RECALL_CACHE.get(cache_key)
        if cached is not None and (now_mono - cached[0]) < _RECALL_CACHE_TTL:
            return [dict(item) for item in cached[1]]

    init_memory_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if active_only:
        clauses.append("active = 1")
    if t_val:
        clauses.append("tier = ?")
        params.append(t_val)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(eff_limit)
    for attempt in range(2):
        try:
            with db.managed_connection(db_path, read_only=True) as conn:
                rows = conn.execute(
                    f"SELECT id, kind, tier, subject, content, created_at, updated_at, "
                    f"source, confidence, active, pinned FROM memories {where} "
                    f"ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?",
                    tuple(params),
                ).fetchall()
                result = [dict(row) for row in rows]
                with _RECALL_CACHE_LOCK:
                    if _RECALL_CACHE_GEN == gen:
                        if len(_RECALL_CACHE) > 64:
                            _RECALL_CACHE.clear()
                        _RECALL_CACHE[cache_key] = (
                            time.monotonic(),
                            [dict(r) for r in result],
                        )
                return result
        except sqlite3.OperationalError:
            if attempt == 0:
                reset_init_cache(db_path)
                init_memory_db(db_path, force=True)
                continue
            log.exception("Không đọc được ký ức")
            return []
        except sqlite3.Error:
            log.exception("Không đọc được ký ức")
            return []
    return []


def search_memories(
    query: str,
    *,
    tier: str | None = None,
    active_only: bool = True,
    limit: int = 50,
    db_path=None,
) -> list[dict]:
    """Tìm kiếm ký ức cho người dùng (hỗ trợ tiếng Việt có dấu và không dấu)."""
    if not config.MEMORY_DB_ENABLED:
        return []
    rows = list_memories(
        active_only=active_only, tier=tier, limit=max(100, int(limit)), db_path=db_path
    )
    q = (query or "").strip()
    if not q:
        return rows[: max(1, int(limit))]
    q_norm = _strip_diacritics(q).casefold()
    q_tokens = _match_tokens(q)
    matched: list[dict] = []
    for row in rows:
        content = str(row.get("content") or "")
        subject = str(row.get("subject") or "")
        kind = str(row.get("kind") or "")
        hay = _strip_diacritics(f"{content} {subject} {kind}").casefold()
        if q_norm in hay or (q_tokens and q_tokens <= _match_tokens(f"{content} {subject}")):
            matched.append(row)
            if len(matched) >= max(1, int(limit)):
                break
    return matched


def delete_memory_by_id(
    memory_id: int,
    *,
    force: bool = False,
    db_path=None,
) -> bool:
    """Vô hiệu hóa mềm một ký ức theo ``id`` (tôn trọng ``pinned`` trừ khi ``force=True``)."""
    if not config.MEMORY_DB_ENABLED:
        return False
    init_memory_db(db_path)
    now = _now_iso()
    pin_clause = "" if force else " AND pinned = 0"
    try:
        with db.write_transaction(db_path) as conn:
            cur = conn.execute(
                f"UPDATE memories SET active = 0, updated_at = ? "
                f"WHERE id = ? AND active = 1{pin_clause}",
                (now, int(memory_id)),
            )
            deleted = int(cur.rowcount or 0) > 0
        if deleted:
            _invalidate_recall_cache(db_path)
        return deleted
    except sqlite3.Error:
        log.exception("Không xóa được ký ức id=%s", memory_id)
        return False


def clear_all_memories(
    *,
    confirm: bool = False,
    include_pinned: bool = False,
    db_path=None,
) -> int:
    """Xóa mềm toàn bộ ký ức đang hoạt động khi người dùng xác nhận tường minh."""
    if not config.MEMORY_DB_ENABLED or not confirm:
        return 0
    init_memory_db(db_path)
    now = _now_iso()
    pin_clause = "" if include_pinned else " AND pinned = 0"
    try:
        with db.write_transaction(db_path) as conn:
            cur = conn.execute(
                f"UPDATE memories SET active = 0, updated_at = ? WHERE active = 1{pin_clause}",
                (now,),
            )
            count = int(cur.rowcount or 0)
        if count > 0:
            _invalidate_recall_cache(db_path)
        return count
    except sqlite3.Error:
        log.exception("Không xóa được toàn bộ ký ức")
        return 0


def list_active_tasks(*, limit: int = 10, db_path=None) -> list[dict]:
    """Liệt kê các nhiệm vụ còn đang mở (tầng ``task``)."""
    return list_memories(
        active_only=True, tier=MemoryTier.TASK.value, limit=limit, db_path=db_path
    )


def complete_task_memory(memory_id: int, *, db_path=None) -> bool:
    """Đánh dấu một nhiệm vụ trong Task Memory đã hoàn thành."""
    return delete_memory_by_id(memory_id, force=True, db_path=db_path)


_MIN_RECALL_CONFIDENCE = 0.45
_MIN_RECALL_SCORE = 1.05

_GENERIC_RECALL_TOKENS = frozenset(
    {
        "nghe", "nhe", "thu", "hom", "nay", "minh", "ban", "giup", "nho",
        "nua", "chuyen", "sang", "doi", "noi", "hoi", "biet", "thay", "lam",
        "xem", "vui", "buon", "cau", "chut", "nhieu", "hon", "cung", "rat",
        "qua", "luon", "dang", "chua", "van", "moi", "nhung", "nhu", "the",
        "nao", "sao", "dau", "day", "kia", "vua", "tung", "that", "ngay",
        "tuan", "nam", "toi", "chao", "cam", "xin", "hay", "tot", "dep",
        "het", "chi", "can", "muon", "phai", "nen", "lai", "len", "xuong",
        "ngan", "dai", "khoang", "thoi", "cua", "cho", "voi", "ve",
    }
)

_EXPLICIT_NO_MEMORY_CUES = (
    "khong dung ky uc",
    "dung dung ky uc",
    "bo qua ky uc",
    "dung nhac ky uc",
    "khong nhac ky uc",
    "khong dung thong tin cu",
    "dung dung thong tin cu",
)

_STANDALONE_CREATIVE_CUES = (
    "ke cho minh nghe",
    "ke chuyen",
    "ke mot cau chuyen",
    "ke cau chuyen",
    "viet tho",
    "lam tho",
    "sang tac",
)

_STANDALONE_TOPIC_SWITCH_CUES = (
    "bo chuyen",
    "doi chu de",
    "chuyen chu de",
    "thoi khong noi chuyen",
)

_STANDALONE_KNOWLEDGE_CUES = (
    "giai thich",
    "tai sao",
    "vi sao",
    "khac nhau",
    "dinh luat",
    "nguyen ly",
    "thu do cua",
    "cong thuc",
)

_PERSONAL_MEMORY_REF_CUES = (
    "cua minh",
    "minh thich",
    "minh ghet",
    "minh hoc",
    "minh lam",
    "que minh",
    "ten minh",
    "sinh nhat minh",
    "muc tieu",
    "du an cua minh",
    "nho ve minh",
    "ky uc cua minh",
    "so thich",
    "thuc uong",
    "do uong",
    "mon an",
    "mon ruot",
    "gu do",
    "nghe gi",
    "xuat than",
    "o dau",
)


def _diacritic_tokens(text: str) -> set[str]:
    if not text:
        return set()
    low = unicodedata.normalize("NFC", str(text)).casefold()
    return {w for w in _WORD_RE.findall(low) if len(w) >= 3}


def should_skip_memory_recall(query: str) -> bool:
    """Trả True nếu câu hỏi là yêu cầu độc lập hoặc người dùng yêu cầu không dùng ký ức cũ."""
    norm, _ = _norm_with_map(query or "")
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return True
    if any(cue in norm for cue in _EXPLICIT_NO_MEMORY_CUES):
        return True
    if any(cue in norm for cue in _STANDALONE_TOPIC_SWITCH_CUES):
        return True
    has_personal_ref = any(cue in norm for cue in _PERSONAL_MEMORY_REF_CUES)
    if has_personal_ref:
        return False
    if any(cue in norm for cue in _STANDALONE_CREATIVE_CUES):
        return True
    if any(cue in norm for cue in _STANDALONE_KNOWLEDGE_CUES):
        return True
    return False

_KIND_QUERY_HINTS = {
    "identity_name": ("ten", "goi", "ai day", "la ai", "goi minh", "danh xung"),
    "birthday": ("sinh nhat", "ngay sinh", "bao nhieu tuoi", "tuoi", "ngay ra doi"),
    "preference": (
        "thich", "ghet", "me", "so thich", "khoai", "ghien",
        "uong gi", "do uong", "an gi", "mon an", "hay uong", "hay an",
        "yeu thich", "thuc uong", "gu", "mon ruot", "do an",
    ),
    "study": ("hoc", "truong", "mon hoc", "nganh", "sinh vien", "chuyen nganh", "dai hoc"),
    "work": (
        "cong viec", "viec lam", "di lam", "van phong", "nghe nghiep",
        "nghe gi", "lam nghe", "chuyen mon", "co quan", "linh vuc", "cong ty",
    ),
    "location": (
        "o dau", "noi o", "thanh pho", "song o", "que", "cu tru",
        "dia chi", "tinh nao", "xuat than", "o tinh", "o thanh pho",
    ),
    "project": ("du an",),
    "goal": (
        "muc tieu", "uoc mo", "du dinh", "ke hoach", "dinh huong",
        "du tinh", "sap toi", "phan dau",
    ),
}

_CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    "drink": ("uong", "thuc uong", "do uong", "ca phe", "tra", "sua", "nuoc ep", "sinh to"),
    "food": ("an", "mon an", "do an", "bun", "pho", "com", "banh", "lau", "mi"),
    "work": ("nghe", "cong viec", "viec lam", "ky su", "lap trinh", "cong ty", "co quan", "linh vuc", "chuyen mon"),
    "study": ("hoc", "nganh", "truong", "sinh vien", "dai hoc", "mon hoc"),
    "location": ("song", "que", "tinh", "thanh pho", "cu tru", "xuat than", "dia chi"),
    "goal": ("muc tieu", "uoc mo", "du dinh", "ke hoach", "dinh huong", "du tinh", "marathon"),
    "birthday": ("sinh nhat", "ngay sinh", "tuoi"),
    "name": ("ten", "goi minh", "danh xung"),
}

_MEMORY_QUESTION_CUES = (
    "gi", "nao", "dau", "ai", "nho", "minh", "cua minh", "ban biet", "con nho",
)


def _extract_concepts(tokens: set[str], normalized_text: str) -> set[str]:
    found: set[str] = set()
    for concept, cues in _CONCEPT_GROUPS.items():
        for cue in cues:
            if " " in cue:
                if cue in normalized_text:
                    found.add(concept)
                    break
            elif cue in tokens:
                found.add(concept)
                break
    return found


def _kind_matches_query(kind: str, query_tokens: set[str], normalized_query: str) -> bool:
    hints = _KIND_QUERY_HINTS.get(kind or "")
    if not hints:
        return False
    for hint in hints:
        if " " in hint:
            if hint in normalized_query:
                return True
        elif hint in query_tokens:
            return True
    return False


def recall_memories(query: str, *, limit: int = 3, db_path=None) -> list[dict]:
    """Truy hồi fact đang hoạt động liên quan tới ``query``.

    Chấm điểm trùng token, ưu tiên fact ngắn gọn và có subject khớp. Không
    dùng embedding; số fact nhỏ nên quét in-memory rất nhẹ.
    """
    if not config.MEMORY_DB_ENABLED:
        return []
    normalized_query, _ = _norm_with_map(query or "")
    normalized_query = re.sub(r"\s+", " ", normalized_query).strip()
    if not normalized_query:
        return []
    if any(cue in normalized_query for cue in _EXPLICIT_NO_MEMORY_CUES):
        return []
    query_tokens = _tokens(query)
    specific_query_tokens = query_tokens - _GENERIC_RECALL_TOKENS
    query_diac_tokens = _diacritic_tokens(query)
    init_memory_db(db_path)
    scan_limit = max(200, int(config.MEMORY_MAX_FACTS))
    resolved_path = db.resolve_db_path(db_path)
    try:
        _st = resolved_path.stat()
        file_sig = (int(_st.st_ino), int(_st.st_mtime_ns), int(_st.st_size))
    except OSError:
        file_sig = None
    cache_key = (str(resolved_path), "recall", scan_limit, file_sig)
    now_mono = time.monotonic()
    rows = None
    with _RECALL_CACHE_LOCK:
        gen = _RECALL_CACHE_GEN
        cached = _RECALL_CACHE.get(cache_key)
        if cached is not None and (now_mono - cached[0]) <= _RECALL_CACHE_TTL:
            rows = cached[1]
    if rows is None:
        for attempt in range(2):
            try:
                with db.managed_connection(db_path, read_only=True) as conn:
                    fetched = conn.execute(
                        "SELECT id, kind, tier, subject, content, updated_at, source, confidence, pinned "
                        "FROM memories WHERE active = 1 "
                        "ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?",
                        (scan_limit,),
                    ).fetchall()
                    rows = [dict(r) for r in fetched]
                with _RECALL_CACHE_LOCK:
                    if _RECALL_CACHE_GEN == gen:
                        if len(_RECALL_CACHE) > 64:
                            _RECALL_CACHE.clear()
                        _RECALL_CACHE[cache_key] = (time.monotonic(), rows)
                break
            except sqlite3.OperationalError:
                if attempt == 0:
                    reset_init_cache(db_path)
                    init_memory_db(db_path, force=True)
                    continue
                log.exception("Không truy hồi được ký ức")
                return []
            except sqlite3.Error:
                log.exception("Không truy hồi được ký ức")
                return []
        if rows is None:
            return []

    query_concepts = _extract_concepts(query_tokens, normalized_query)
    has_question_cue = (
        "?" in (query or "")
        or any(
            (c in normalized_query if " " in c else c in query_tokens)
            for c in _MEMORY_QUESTION_CUES
        )
    )

    scored: list[tuple[float, int, dict]] = []
    for row in rows:
        content = str(row["content"] or "").strip()
        if not content:
            continue
        conf = float(row.get("confidence") if row.get("confidence") is not None else 1.0)
        is_pinned = int(row["pinned"] or 0)
        if conf < _MIN_RECALL_CONFIDENCE and not is_pinned:
            continue
        subject_tokens = _tokens(str(row["subject"] or "").replace("_", " "))
        content_tokens = _tokens(content)
        fact_specific = (content_tokens | subject_tokens) - _GENERIC_RECALL_TOKENS
        overlap = specific_query_tokens & fact_specific
        kind_match = _kind_matches_query(
            str(row["kind"] or ""), query_tokens, normalized_query
        )
        concept_overlap: set[str] = set()
        if query_concepts and has_question_cue:
            norm_content = _strip_diacritics(content).casefold()
            row_concepts = _extract_concepts(content_tokens | subject_tokens, norm_content)
            concept_overlap = query_concepts & row_concepts
        if not overlap and not kind_match and not concept_overlap:
            continue
        subject_hit = bool(subject_tokens & specific_query_tokens)
        diac_overlap = query_diac_tokens & _diacritic_tokens(content)
        # Nếu chỉ khớp đúng 1 token mà không có kind_match/concept_overlap/subject_hit,
        # bắt buộc khớp chính xác dấu tiếng Việt để tránh đồng âm không dấu ("đời" vs "đổi", "chuyện" vs "chuyển").
        if (
            len(overlap) == 1
            and not kind_match
            and not concept_overlap
            and not subject_hit
        ):
            tok = next(iter(overlap))
            if not any(_strip_diacritics(dw).casefold() == tok for dw in diac_overlap):
                continue
        length_penalty = 1.0 + math.log1p(len(content) / 160.0)
        score = (len(overlap) ** 2) / length_penalty
        if diac_overlap and overlap:
            score += 0.45
        if subject_hit:
            score += 1.0
        if concept_overlap:
            score += 1.5 * len(concept_overlap)
        if kind_match:
            score += 1.25
        if score < _MIN_RECALL_SCORE:
            continue
        if str(row["kind"] or "") in STABLE_KINDS:
            score += 0.25
        score += 0.2 * max(0.0, min(1.0, conf))
        if is_pinned:
            score += 0.35
        scored.append((score, int(row["id"]), dict(row)))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    results: list[dict] = []
    for _, _, row in scored:
        results.append(
            {
                "role": "user",
                "content": row["content"],
                "kind": row.get("kind") or "fact",
                "subject": row.get("subject") or "",
                "source": row.get("source") or "explicit",
                "tier": row.get("tier") or "long_term",
            }
        )
        if len(results) >= max(1, int(limit)):
            break
    return results


def format_memories(items: list[dict], max_chars: int = 700) -> str:
    """Định dạng fact đã nhớ cho prompt. Không lặp lại transcript, giới hạn chặt."""
    if not items or max_chars <= 0:
        return ""
    lines: list[str] = []
    total = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        content = _clip_memory_text(item.get("content") or "", MAX_MEMORY_ITEM_CHARS)
        if not content:
            continue
        label = KIND_LABELS.get(str(item.get("kind") or ""), "ghi nhớ")
        src = str(item.get("source") or "explicit").strip().lower()
        tier = str(item.get("tier") or "long_term").strip().lower()
        if src == "explicit":
            tag = f"{label}, đã xác nhận"
        elif tier == "short_term":
            tag = f"{label}, suy luận/tạm thời"
        else:
            tag = f"{label}, suy luận"
        line = f"- ({tag}) {content}"
        sep = 1 if lines else 0
        if total + sep + len(line) > max_chars:
            remaining = max_chars - total - sep
            prefix = f"- ({tag}) "
            if remaining > len(prefix) + 16:
                clipped = _clip_memory_text(content, remaining - len(prefix))
                if clipped:
                    lines.append(prefix + clipped)
            break
        lines.append(line)
        total += sep + len(line)
    return "\n".join(lines)



_FORGET_RE = re.compile(
    r"^(?:hay |hay la |lam on |giup minh )?"
    r"(?:quen|dung nho|xoa)"
    r"(?: thong tin| da nho| thong tin da nho)?"
    r"(?: ve)?"
    r"\b(.*)$"
)

_REMEMBER_RE = re.compile(
    r"^(?:hay |hay la |lam on |giup minh )?"
    r"(?:nho giup minh|nho cho minh|nho rang|nho la|ghi nho|nho)\b(.*)$"
)

_FROM_NOW_RE = re.compile(r"^(?:tu gio|tu nay|tu bay gio)\b(.*)$")

_AUTO_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("identity_name", re.compile(r"^(?:minh ten|ten minh|ten cua minh|minh la)\s+(?:la\s+)?(.+)$")),
    ("birthday", re.compile(r"^sinh nhat (?:cua )?minh\s+(?:la\s+)?(.+)$")),
    ("location", re.compile(r"^minh\s+(?:dang )?(?:o|song o|o tai)\s+(.+)$")),
    ("study", re.compile(r"^minh\s+(?:dang )?(?:hoc|on thi)\s+(.+)$")),
    ("work", re.compile(r"^minh\s+(?:dang )?(?:lam|lam viec)\s+(.+)$")),
    ("project", re.compile(r"^minh\s+(?:dang )?(?:lam )?(?:du an|project)\s+(.+)$")),
    ("goal", re.compile(r"^muc tieu (?:cua )?minh\s+(?:la\s+)?(.+)$")),
    ("preference", re.compile(r"^minh\s+(?:rat |kha )?(?:thich|ghet|me|ua|khong thich)\s+(.+)$")),
]


_FACT_HINTS = (
    "ten", "sinh nhat", "thich", "ghet", "me ", "ua ", "hoc", "lam ",
    " o ", "du an", "muc tieu", "ngay", "so dien thoai", "email", "dia chi",
    "tuoi", "con ", "vo ", "chong ",
)


def _has_fact_hint(text: str) -> bool:
    normalized, _ = _norm_with_map(text or "")
    return any(hint in normalized for hint in _FACT_HINTS)


def _looks_like_question(normalized: str) -> bool:
    return "?" in normalized or normalized.startswith(
        ("gi ", "gi?", "sao ", "the nao", "o dau", "ai ", "khi nao", "bao nhieu")
    )


def _canonical_fact(kind: str, object_text: str, original: str) -> str:
    object_text = object_text.strip(" \t\r\n:,-–—.")
    if not object_text:
        return ""
    if kind == "identity_name":
        return f"Tên mình là {object_text}"
    if kind == "birthday":
        return f"Sinh nhật mình là {object_text}"
    if kind == "location":
        return f"Mình ở {object_text}"
    if kind == "study":
        return f"Mình đang học {object_text}"
    if kind == "work":
        return f"Mình đang làm {object_text}"
    if kind == "project":
        return f"Dự án mình đang làm là {object_text}"
    if kind == "goal":
        return f"Mục tiêu của mình là {object_text}"
    return original.strip()


def detect_memory_command(text: str) -> dict | None:
    """Phát hiện yêu cầu nhớ/quên hoặc fact ổn định cần tự ghi.

    Trả về ``{"action": "remember"|"forget", ...}`` hoặc ``None``.
    Không bao giờ xóa khi đối tượng quên không rõ ràng.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    original = text.strip()
    normalized, index_map = _norm_with_map(original)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return None

    if not normalized.startswith("quen mat"):
        match = _FORGET_RE.match(normalized)
        if match:
            target = _slice_original(original, index_map, match.start(1))
            target = re.sub(r"\s+(?:di|nhe|nha|giup minh)$", "", target).strip()
            if not target:
                return None
            return {"action": "forget", "target": target, "explicit": True}

    match = _REMEMBER_RE.match(normalized)
    if match:
        content = _slice_original(original, index_map, match.start(1))
        content = content.strip(" \t\r\n:,-–—.")
        if not content:
            return None
        bare = not re.match(
            r"^(?:nho giup minh|nho cho minh|nho rang|nho la|ghi nho)",
            normalized,
        )
        has_colon = ":" in original[: match.end(1) + 2]
        if bare and not has_colon and not _has_fact_hint(content):
            return None
        kind = classify_memory(content)
        return {
            "action": "remember",
            "content": content,
            "kind": kind,
            "subject": _extract_subject(kind, content),
            "explicit": True,
        }

    match = _FROM_NOW_RE.match(normalized)
    if match:
        content = _slice_original(original, index_map, match.start(1))
        content = content.strip(" \t\r\n:,-–—.")
        if not content:
            return None
        kind = classify_memory(content)
        return {
            "action": "remember",
            "content": content,
            "kind": kind,
            "subject": _extract_subject(kind, content),
            "explicit": True,
        }

    if _looks_like_question(normalized) or len(normalized) > 220:
        return None
    for kind, pattern in _AUTO_PATTERNS:
        match = pattern.match(normalized)
        if not match:
            continue
        object_text = _slice_original(original, index_map, match.start(1))
        content = _canonical_fact(kind, object_text, original)
        if not content or len(content) > 240:
            return None
        return {
            "action": "remember",
            "content": content,
            "kind": kind,
            "subject": _extract_subject(kind, content),
            "explicit": False,
        }
    return None


def maybe_remember(text: str, db_path=None) -> dict | None:
    """Tự ghi fact ổn định; bỏ qua thông tin tạm thời/cảm xúc nhất thời."""
    command = detect_memory_command(text)
    if not command or command.get("action") != "remember":
        return None
    if not command.get("explicit") and command.get("kind") in TEMPORARY_KINDS:
        return None
    if not command.get("explicit") and command.get("kind") not in STABLE_KINDS:
        return None
    memory_id = remember(
        command["content"],
        kind=command.get("kind"),
        subject=command.get("subject"),
        source="explicit" if command.get("explicit") else "inferred",
        db_path=db_path,
    )
    if not memory_id:
        return None
    command["id"] = memory_id
    return command
