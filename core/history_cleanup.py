"""Tự động xóa lịch sử trò chuyện quá hạn (mặc định 30 ngày).

Phạm vi dọn dẹp — CHỈ dữ liệu thuộc *lịch sử trò chuyện*:

1. ``data/chat_history.json`` — transcript chat dạng danh sách message.
   Chỉ xóa message có ``timestamp`` (hoặc ``ts``/``created_at``) cũ hơn hạn.
   Message **không có timestamp** (dữ liệu cũ ghi trước khi có tính năng này,
   hoặc các dòng không xác định được tuổi) **được giữ lại** — không xóa mù.
2. ``proactive_history`` (SQLite, bảng ``created_at``) — lịch sử câu chủ động
   của cùng hệ thống hội thoại. Đây là bảng lịch sử, KHÔNG phải Memory.

Tuyệt đối KHÔNG chạm:
- ``memories`` (Memory dài hạn) — ký ức người dùng.
- ``personality_state`` (cấu hình tính cách).
- ``events`` (lịch/nhắc hẹn).
- ``data/face_config.json`` (cài đặt người dùng).
- ``berry_migrations`` và mọi bảng khác.

Thiết kế:
- Thuần Python + sqlite3, **không Qt, không gọi LLM**.
- Mọi thao tác ghi đều qua file tạm + ``os.replace`` (atomic), hoặc transaction.
- Lỗi ở bất kỳ bước nào đều bị nuốt + log; không bao giờ raise ra ngoài.
- Không xóa nhiều lần đồng thời: cờ ``_running`` + ``_last_run`` chống chồng.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import config, db

log = logging.getLogger(__name__)

STAMP_KEY = "timestamp"

_TIME_KEYS = ("timestamp", "ts", "created_at", "time")

MIN_INTERVAL_SECONDS = 6 * 60 * 60

_RUN_LOCK = threading.Lock()
_running = False
_last_run = 0.0

# Khóa dùng chung cho mọi thao tác đọc–sửa–ghi ``chat_history.json``.
# ``_purge_json_history`` và ``app.bootstrap.save_json`` (chạy trong
# ``_HistorySaveWorker``) phải cùng lấy khóa này để không ghi đè lẫn nhau.
_JSON_WRITE_LOCK = threading.RLock()
_NOOP_LOCK = contextlib.nullcontext()


def json_history_lock(path=None):
    """Trả khóa ghi dùng chung nếu ``path`` là file lịch sử chat.

    Đường dẫn khác (ví dụ ``berry_config.json``) nhận context manager rỗng để
    không làm chậm các lần ghi cấu hình không liên quan.
    """
    try:
        target = Path(path if path is not None else config.HISTORY_PATH).resolve()
        history = Path(config.HISTORY_PATH).resolve()
    except (OSError, RuntimeError):
        target = Path(path if path is not None else config.HISTORY_PATH)
        history = Path(config.HISTORY_PATH)
    return _JSON_WRITE_LOCK if target == history else _NOOP_LOCK


def retention_days() -> int:
    return int(getattr(config, "CHAT_HISTORY_RETENTION_DAYS", 30))


_EPOCH_MIN = 946684800.0  # 2000-01-01T00:00:00
_EPOCH_MAX = 4102444800.0  # 2100-01-01T00:00:00
_COMPACT_FORMATS = (("%Y%m%d", 8), ("%Y%m%d%H%M%S", 14))


def _naive_local(value: datetime) -> datetime:
    """Chuẩn hóa datetime về giờ địa phương không timezone để so sánh an toàn."""
    if value.tzinfo is not None:
        return value.astimezone().replace(tzinfo=None)
    return value


def _parse_compact_date(text: str) -> datetime | None:
    """Nhận dạng ``YYYYMMDD`` / ``YYYYMMDDHHMMSS`` thay vì coi là epoch."""
    for fmt, length in _COMPACT_FORMATS:
        if len(text) == length and text.isdigit():
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
    return None


def _parse_epoch(value) -> datetime | None:
    """Chỉ chấp nhận epoch trong khoảng hợp lý (2000–2100), hỗ trợ mili-giây."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if 1e12 <= number <= _EPOCH_MAX * 1000:
        number /= 1000.0
    if not (_EPOCH_MIN <= number <= _EPOCH_MAX):
        return None
    try:
        return datetime.fromtimestamp(number)
    except (OverflowError, OSError, ValueError):
        return None


def _parse_time(value) -> datetime | None:
    """Nhận ISO-8601/epoch/chuỗi số; trả ``None`` nếu không đọc được.

    Số dạng ``YYYYMMDD`` (ví dụ ``20240101``) được hiểu là ngày, không phải
    epoch 1970. Epoch ngoài khoảng 2000–2100 bị từ chối để message được giữ
    lại thay vì xóa oan.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return _naive_local(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        compact = _parse_compact_date(str(int(value)))
        if compact is not None:
            return compact
        return _parse_epoch(value)
    text = str(value).strip()
    if not text:
        return None
    iso = text[:-1] + "+00:00" if text[-1:] in ("Z", "z") else text
    try:
        return _naive_local(datetime.fromisoformat(iso))
    except ValueError:
        pass
    compact = _parse_compact_date(text)
    if compact is not None:
        return compact
    return _parse_epoch(text)


def _message_time(message: dict) -> datetime | None:
    for key in _TIME_KEYS:
        if key in message:
            parsed = _parse_time(message.get(key))
            if parsed is not None:
                return parsed
    return None


def purge_history_list(
    history: list,
    *,
    now: datetime | None = None,
    days: int | None = None,
) -> tuple[list, int]:
    """Trả ``(history_mới, số_message_đã_xóa)``.

    Giữ nguyên message không có timestamp (không xác định được tuổi).
    Giữ nguyên cặp hỏi–đáp nếu cả hai còn hạn.
    """
    if not isinstance(history, list):
        return history, 0
    cutoff = (now or datetime.now()) - timedelta(days=int(days or retention_days()))
    kept: list = []
    removed = 0
    for item in history:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        stamp = _message_time(item)
        if stamp is not None and stamp < cutoff:
            removed += 1
            continue
        kept.append(item)
    return kept, removed


def _purge_json_history(path: Path, days: int) -> int:
    """Dọn ``chat_history.json`` atomically. Trả số message đã xóa.

    Toàn bộ chuỗi đọc–lọc–ghi nằm trong ``_JSON_WRITE_LOCK`` để không chạy
    song song với ``app.bootstrap.save_json`` (luồng ghi duy nhất của app).
    """
    with _JSON_WRITE_LOCK:
        try:
            if not path.exists():
                return 0
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else []
        except (OSError, ValueError):
            log.debug("Không đọc được %s, bỏ qua dọn dẹp", path, exc_info=True)
            return 0
        if not isinstance(data, list) or not data:
            return 0
        kept, removed = purge_history_list(data, days=days)
        if removed <= 0:
            return 0
        tmp = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            tmp.write_text(
                json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, path)
        except OSError:
            log.debug("Không ghi được %s", path, exc_info=True)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return 0
        return removed


def _purge_proactive_history(
    days: int,
    now: datetime | None = None,
    db_path=None,
) -> int:
    """Dọn bảng ``proactive_history`` (SQLite) bằng transaction.

    Bảng này là lịch sử câu chủ động của hệ hội thoại, KHÔNG phải Memory.
    Không đụng bảng nào khác. ``db_path`` cho phép caller dùng DB tạm/khác
    thay vì luôn ghi vào ``config.DB_PATH``.
    """
    cutoff = (now or datetime.now()) - timedelta(days=int(days))
    cutoff_iso = cutoff.isoformat(timespec="seconds")
    try:
        with db.write_transaction(db_path or config.DB_PATH, timeout=10.0) as conn:
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='proactive_history'"
            ).fetchone()
            if not table:
                return 0
            cur = conn.execute(
                "DELETE FROM proactive_history WHERE created_at < ?",
                (cutoff_iso,),
            )
            return int(cur.rowcount or 0)
    except (sqlite3.Error, OSError):
        log.debug("Không dọn được proactive_history", exc_info=True)
        return 0


def purge_expired_history(
    *,
    now: datetime | None = None,
    days: int | None = None,
    force: bool = False,
    purge_json: bool = True,
    db_path=None,
) -> dict:
    """Chạy một lượt dọn dẹp. An toàn để gọi nhiều nơi.

    Chống chồng: nếu đang chạy hoặc vừa chạy trong ``MIN_INTERVAL_SECONDS``
    thì trả ngay ``{'skipped': True}``. Lỗi không bao giờ raise.

    Khi ``purge_json=False``, chỉ dọn bảng SQLite ``proactive_history`` và để
    caller (GUI + ``_HistorySaveWorker``) lọc ``self._history`` tại chỗ rồi ghi
    qua một luồng ghi JSON duy nhất nhằm loại bỏ race condition mất tin nhắn.

    ``db_path`` (tùy chọn) quyết định DB chứa ``proactive_history``; bỏ trống
    thì dùng ``config.DB_PATH`` như trước.

    Trả dict: ``{'skipped', 'json_removed', 'db_removed', 'days'}``.
    """
    global _running, _last_run
    retention = int(days if days is not None else retention_days())
    if retention <= 0:
        return {"skipped": True, "reason": "retention_disabled", "days": retention}
    now_mono = time.monotonic()
    with _RUN_LOCK:
        if _running:
            return {"skipped": True, "reason": "already_running", "days": retention}
        if not force and (_last_run and (now_mono - _last_run) < MIN_INTERVAL_SECONDS):
            return {"skipped": True, "reason": "too_soon", "days": retention}
        _running = True
    try:
        json_removed = (
            _purge_json_history(config.HISTORY_PATH, retention)
            if purge_json
            else 0
        )
        db_removed = _purge_proactive_history(
            retention, now=now, db_path=db_path
        )
        with _RUN_LOCK:
            _last_run = now_mono
        if json_removed or db_removed:
            log.info(
                "Dọn lịch sử trò chuyện quá %d ngày: %d message JSON, %d dòng proactive",
                retention,
                json_removed,
                db_removed,
            )
        return {
            "skipped": False,
            "json_removed": json_removed,
            "db_removed": db_removed,
            "days": retention,
        }
    except Exception:
        log.debug("Dọn lịch sử trò chuyện lỗi", exc_info=True)
        return {"skipped": False, "json_removed": 0, "db_removed": 0, "days": retention}
    finally:
        with _RUN_LOCK:
            _running = False
