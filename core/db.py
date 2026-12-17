"""Lớp quản lý kết nối SQLite tập trung cho toàn bộ Berry (``data/berry.db``).

Cung cấp:
- Cấu hình đồng nhất trên mọi kết nối: ``WAL``, ``foreign_keys=ON``,
  ``busy_timeout=10000``, ``synchronous=FULL``.
- Context manager ``managed_connection`` đảm bảo luôn đóng kết nối.
- Context manager ``write_transaction`` với khóa tiến trình + ``BEGIN IMMEDIATE``
  + tự động ``COMMIT`` / ``ROLLBACK`` + retry khi gặp khóa tạm thời.
- Backup/Restore an toàn theo chuẩn SQLite Online Backup API (tương thích WAL).
- Kiểm tra toàn vẹn ``check_integrity`` (``integrity_check`` + ``foreign_key_check``).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Iterator

from . import config

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 15.0
DEFAULT_BUSY_TIMEOUT_MS = 10000
DEFAULT_WRITE_RETRIES = 3

REMINDER_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminder_sent_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL,
    trigger_date TEXT NOT NULL,
    reminded_at TEXT NOT NULL,
    reminder_type TEXT NOT NULL DEFAULT 'pre',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    UNIQUE (event_id, trigger_date)
)
"""

REMINDER_INDEX = """
CREATE INDEX IF NOT EXISTS idx_reminder_sent_date
    ON reminder_sent_log (trigger_date)
"""

_WRITE_LOCK = threading.RLock()
_WAL_CONFIGURED: set[str] = set()
_ENSURED_DIRS: set[str] = set()
_REMINDER_INIT_DONE: dict[str, tuple[int, int]] = {}
_WAL_LOCK = threading.Lock()


def _path_key(path: Path) -> str:
    raw = str(path)
    if raw == ":memory:":
        return ":memory:"
    return os.path.abspath(raw)


def _db_file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _ensure_parent_dir(path: Path) -> None:
    parent_key = os.path.abspath(str(path.parent))
    with _WAL_LOCK:
        if parent_key in _ENSURED_DIRS:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WAL_LOCK:
        if len(_ENSURED_DIRS) > 64:
            _ENSURED_DIRS.clear()
        _ENSURED_DIRS.add(parent_key)


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    return Path(db_path) if db_path is not None else Path(config.DB_PATH)


def _configure_connection(
    conn: sqlite3.Connection,
    path_key: str,
    *,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    connect_timeout_ms: int = 0,
    read_only: bool = False,
) -> None:
    conn.row_factory = sqlite3.Row
    target_busy = max(1000, int(busy_timeout_ms))
    if connect_timeout_ms < target_busy:
        conn.execute(f"PRAGMA busy_timeout = {target_busy}")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA temp_store = MEMORY")

    if path_key != ":memory:":
        need_wal = False
        with _WAL_LOCK:
            if path_key not in _WAL_CONFIGURED:
                need_wal = True
        if need_wal:
            try:
                mode_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                mode = str(mode_row[0]).lower() if mode_row else ""
                if mode == "wal":
                    with _WAL_LOCK:
                        if len(_WAL_CONFIGURED) > 64:
                            _WAL_CONFIGURED.clear()
                        _WAL_CONFIGURED.add(path_key)
            except sqlite3.OperationalError:
                log.debug("Không thể bật WAL cho %s", path_key, exc_info=True)
        if not read_only:
            try:
                conn.execute("PRAGMA synchronous = FULL")
            except sqlite3.OperationalError:
                pass


def connect(
    db_path: Path | str | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    isolation_level: str | None = "",
    read_only: bool = False,
) -> sqlite3.Connection:
    """Mở kết nối SQLite chuẩn hóa với WAL, foreign_keys=ON và busy_timeout."""
    path = resolve_db_path(db_path)
    path_str = str(path)
    if path_str != ":memory:":
        _ensure_parent_dir(path)
        path_key = _path_key(path)
    else:
        path_key = ":memory:"

    eff_timeout = max(1.0, float(timeout))
    try:
        conn = sqlite3.connect(
            path_str,
            timeout=eff_timeout,
            isolation_level=isolation_level,
        )
    except sqlite3.OperationalError:
        if path_str != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                path_str,
                timeout=eff_timeout,
                isolation_level=isolation_level,
            )
        else:
            raise
    try:
        _configure_connection(
            conn,
            path_key,
            busy_timeout_ms=busy_timeout_ms,
            connect_timeout_ms=int(round(eff_timeout * 1000)),
            read_only=read_only,
        )
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def managed_connection(
    db_path: Path | str | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    read_only: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Mở kết nối SQLite và luôn đóng sạch khi rời khỏi khối ``with``."""
    conn = connect(db_path, timeout=timeout, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()


def _is_locked_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


@contextmanager
def write_transaction(
    db_path: Path | str | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_WRITE_RETRIES,
) -> Iterator[sqlite3.Connection]:
    """Thực thi giao dịch ghi an toàn: khóa luồng + ``BEGIN IMMEDIATE`` + rollback khi lỗi."""
    conn = connect(db_path, timeout=timeout, isolation_level=None)
    try:
        with _WRITE_LOCK:
            started = False
            try:
                attempts = max(1, int(retries))
                for attempt in range(attempts):
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        started = True
                        break
                    except sqlite3.OperationalError as exc:
                        if not _is_locked_error(exc) or attempt >= attempts - 1:
                            raise
                        time.sleep(0.05 * (attempt + 1))

                yield conn
                if started and conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if started and conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        log.debug("Rollback SQLite thất bại", exc_info=True)
                raise
    finally:
        conn.close()


def check_integrity(db_path: Path | str | None = None) -> tuple[bool, list[str]]:
    """Chạy ``PRAGMA integrity_check`` và ``PRAGMA foreign_key_check``."""
    errors: list[str] = []
    try:
        with managed_connection(db_path, read_only=True) as conn:
            ic_rows = conn.execute("PRAGMA integrity_check").fetchall()
            for row in ic_rows:
                val = str(row[0])
                if val.lower() != "ok":
                    errors.append(f"integrity_check: {val}")
            fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
            for row in fk_rows:
                errors.append(
                    f"foreign_key_check: table={row[0]} rowid={row[1]} "
                    f"parent={row[2]} fkid={row[3]}"
                )
    except sqlite3.Error as exc:
        errors.append(f"sqlite_error: {exc}")
    return len(errors) == 0, errors


def init_reminder_log(db_path: Path | str | None = None, *, force: bool = False) -> None:
    """Tạo bảng ``reminder_sent_log`` nếu chưa có (idempotent, an toàn migration).

    DDL chạy trong ``write_transaction`` nên nếu lỗi giữa chừng SQLite tự
    rollback, không để lại bảng/index dở dang.
    """
    path = resolve_db_path(db_path)
    key = _path_key(path)
    if not force and key != ":memory:":
        sig = _db_file_sig(path)
        if sig is not None:
            with _WAL_LOCK:
                if _REMINDER_INIT_DONE.get(key) == sig:
                    return
    with write_transaction(db_path) as conn:
        conn.execute(REMINDER_SCHEMA)
        conn.execute(REMINDER_INDEX)
    if key != ":memory:":
        sig = _db_file_sig(path)
        if sig is not None:
            with _WAL_LOCK:
                if len(_REMINDER_INIT_DONE) > 64:
                    _REMINDER_INIT_DONE.clear()
                _REMINDER_INIT_DONE[key] = sig


def _is_missing_reminder_table(exc: Exception) -> bool:
    return "no such table" in str(exc).lower() and "reminder_sent_log" in str(exc).lower()


def claim_reminder(
    event_id: int,
    trigger_date: str,
    reminder_type: str = "pre",
    db_path: Path | str | None = None,
    *,
    reminded_at: str | None = None,
) -> bool:
    """Ghi nhận đã nhắc một cách atomic. Trả ``True`` nếu lần này giành được quyền.

    ``INSERT OR IGNORE`` + unique ``(event_id, trigger_date)`` bảo đảm hai
    worker/tiến trình chỉ có đúng một bên nhận ``True``. Nếu bảng chưa tồn tại
    (database cũ), bảng được tạo rồi thử lại một lần.
    """
    trigger_str = str(trigger_date or "").strip()
    try:
        date.fromisoformat(trigger_str)
    except ValueError as exc:
        raise ValueError(f"trigger_date không hợp lệ: {trigger_date!r}") from exc
    now_iso = datetime.now().isoformat(timespec="seconds")
    reminded_iso = str(reminded_at) if reminded_at else now_iso
    params = (
        int(event_id),
        trigger_str,
        reminded_iso,
        str(reminder_type or "pre"),
        now_iso,
    )
    sql = """INSERT OR IGNORE INTO reminder_sent_log
                (event_id, trigger_date, reminded_at, reminder_type, created_at)
             VALUES (?, ?, ?, ?, ?)"""
    try:
        with write_transaction(db_path) as conn:
            cursor = conn.execute(sql, params)
            return cursor.rowcount == 1
    except sqlite3.OperationalError as exc:
        if not _is_missing_reminder_table(exc):
            raise
    init_reminder_log(db_path, force=True)
    with write_transaction(db_path) as conn:
        cursor = conn.execute(sql, params)
        return cursor.rowcount == 1


def release_reminder(
    event_id: int,
    trigger_date: str,
    db_path: Path | str | None = None,
) -> bool:
    """Hoàn tác ghi nhận khi phát thông báo thất bại (không đánh dấu sai)."""
    try:
        with write_transaction(db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM reminder_sent_log WHERE event_id = ? AND trigger_date = ?",
                (int(event_id), str(trigger_date)),
            )
            return cursor.rowcount > 0
    except sqlite3.OperationalError as exc:
        if _is_missing_reminder_table(exc):
            return False
        raise


def reminder_was_sent(
    event_id: int,
    trigger_date: str,
    db_path: Path | str | None = None,
) -> bool:
    """Kiểm tra đã nhắc sự kiện trong ngày chưa (dùng cho test/chẩn đoán)."""
    try:
        with managed_connection(db_path, read_only=True) as conn:
            row = conn.execute(
                "SELECT 1 FROM reminder_sent_log "
                "WHERE event_id = ? AND trigger_date = ? LIMIT 1",
                (int(event_id), str(trigger_date)),
            ).fetchone()
            return row is not None
    except sqlite3.OperationalError as exc:
        if _is_missing_reminder_table(exc):
            return False
        raise


def backup_db(
    db_path: Path | str | None = None,
    backup_path: Path | str | None = None,
) -> Path:
    """Sao lưu SQLite an toàn bằng Online Backup API (tương thích WAL).

    Ghi vào file tạm rồi ``os.replace`` sau khi kiểm tra ``quick_check``.
    """
    src_path = resolve_db_path(db_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy database nguồn: {src_path}")

    if backup_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dst_path = src_path.parent / "backups" / f"{src_path.stem}_{stamp}.db"
    else:
        dst_path = Path(backup_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")

    with _WRITE_LOCK:
        if tmp_path.exists():
            tmp_path.unlink()
        src_conn = connect(src_path)
        dst_conn = sqlite3.connect(str(tmp_path), timeout=DEFAULT_TIMEOUT)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
            qc = dst_conn.execute("PRAGMA quick_check").fetchone()
            if not qc or str(qc[0]).lower() != "ok":
                raise sqlite3.DatabaseError(f"Backup quick_check thất bại: {qc}")
        except Exception:
            dst_conn.close()
            src_conn.close()
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        else:
            dst_conn.close()
            src_conn.close()
        os.replace(tmp_path, dst_path)
    return dst_path


def restore_db(
    backup_path: Path | str,
    db_path: Path | str | None = None,
) -> bool:
    """Khôi phục database từ file backup đã kiểm tra toàn vẹn."""
    src_backup = Path(backup_path)
    if not src_backup.is_file():
        raise FileNotFoundError(f"Không tìm thấy file backup: {src_backup}")

    check_conn = sqlite3.connect(f"file:{src_backup.as_posix()}?mode=ro", uri=True)
    try:
        qc = check_conn.execute("PRAGMA quick_check").fetchone()
        if not qc or str(qc[0]).lower() != "ok":
            raise sqlite3.DatabaseError(f"File backup không hợp lệ: {qc}")
    finally:
        check_conn.close()

    dst_path = resolve_db_path(db_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with _WRITE_LOCK:
        src_conn = sqlite3.connect(str(src_backup), timeout=DEFAULT_TIMEOUT)
        dst_conn = connect(dst_path)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
            qc = dst_conn.execute("PRAGMA quick_check").fetchone()
            if not qc or str(qc[0]).lower() != "ok":
                raise sqlite3.DatabaseError(f"Database sau restore lỗi: {qc}")
        finally:
            dst_conn.close()
            src_conn.close()

    dst_key = _path_key(dst_path)
    with _WAL_LOCK:
        _WAL_CONFIGURED.discard(dst_key)
        _REMINDER_INIT_DONE.pop(dst_key, None)
    for hook in list(_RESTORE_HOOKS):
        try:
            hook(dst_path)
        except Exception:
            log.debug("Post-restore hook lỗi", exc_info=True)
    return True


_RESTORE_HOOKS: list = []


def register_restore_hook(callback) -> None:
    """Đăng ký callback dọn cache nội bộ sau khi restore_db() hoàn tất."""
    if callable(callback) and callback not in _RESTORE_HOOKS:
        _RESTORE_HOOKS.append(callback)
