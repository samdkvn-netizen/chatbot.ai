"""Lịch và nhắc hẹn của Berry.

- Tạo bảng SQLite chuẩn.
- Nạp lịch từ file Excel (nếu có openpyxl), có khử trùng và giữ ID ổn định.
- Chạy luồng nền nhắc trước giờ + nhắc bù sau Sleep/Hibernate.
- Lưu lịch sử nhắc bền vững trong SQLite để không nhắc trùng sau khi khởi động lại.
- Nhận diện lệnh thêm lịch qua chat và chỉ ghi khi người dùng xác nhận.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal

from . import config, db

log = logging.getLogger(__name__)

CATCH_UP_MINUTES = max(
    0, int(getattr(config, "SCHEDULER_CATCHUP_MINUTES", 720))
)
SUMMARY_MIN_EVENTS = 2
MAX_REMIND_MIN = 1440


def now_local() -> datetime:
    """Trả về thời điểm hiện tại theo giờ địa phương dạng naive ``datetime``."""
    return datetime.now()


def _coerce_local_naive(dt: datetime | None) -> datetime:
    """Chuẩn hóa ``dt`` về giờ địa phương dạng naive để so sánh an toàn."""
    if dt is None:
        return now_local()
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return dt.astimezone().replace(tzinfo=None)
    return dt.replace(tzinfo=None)

WEEKDAYS = {
    "thứ 2": 0,
    "thứ hai": 0,
    "thu 2": 0,
    "thu hai": 0,
    "thứ 3": 1,
    "thứ ba": 1,
    "thu 3": 1,
    "thu ba": 1,
    "thứ 4": 2,
    "thứ tư": 2,
    "thu 4": 2,
    "thu tu": 2,
    "thứ 5": 3,
    "thứ năm": 3,
    "thu 5": 3,
    "thu nam": 3,
    "thứ 6": 4,
    "thứ sáu": 4,
    "thu 6": 4,
    "thu sau": 4,
    "thứ 7": 5,
    "thứ bảy": 5,
    "thu 7": 5,
    "thu bay": 5,
    "chủ nhật": 6,
    "chu nhat": 6,
    "cn": 6,
    "2": 0,
    "3": 1,
    "4": 2,
    "5": 3,
    "6": 4,
    "7": 5,
    "8": 6,
}

_WEEKDAY_LABELS = {
    0: "Thứ 2",
    1: "Thứ 3",
    2: "Thứ 4",
    3: "Thứ 5",
    4: "Thứ 6",
    5: "Thứ 7",
    6: "Chủ nhật",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    kind TEXT DEFAULT '',
    weekday INTEGER NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    location TEXT,
    remind_min INTEGER DEFAULT 15,
    source TEXT DEFAULT 'manual'
)
"""

# Chặn trùng ở tầng DB cho trường hợp gọi trực tiếp (API/tool) bỏ qua
# ``event_exists``. Không đổi cấu trúc bảng ``events``; chỉ thêm index.
UNIQUE_EVENT_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_unique_key
    ON events (title COLLATE NOCASE, weekday, start_time)
"""


@dataclass
class ExcelImportStats:
    """Thống kê một lần nạp Excel (dùng cho báo cáo và test)."""

    total_rows: int = 0
    valid_rows: int = 0
    duplicate_rows: int = 0
    invalid_rows: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    skipped_manual_duplicates: int = 0
    ok: bool = True
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "duplicate_rows": self.duplicate_rows,
            "invalid_rows": self.invalid_rows,
            "added": self.added,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "skipped_manual_duplicates": self.skipped_manual_duplicates,
            "ok": self.ok,
            "error": self.error,
            "warnings": list(self.warnings),
        }


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    return db.connect(db_path)


def init_db(db_path: Path | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.execute(SCHEMA)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
        if "kind" not in columns:
            conn.execute("ALTER TABLE events ADD COLUMN kind TEXT DEFAULT ''")
        try:
            conn.execute(UNIQUE_EVENT_INDEX)
        except (sqlite3.IntegrityError, sqlite3.OperationalError):
            # Database cũ đã có bản ghi trùng (ví dụ Excel + manual cùng khung
            # giờ). Không được làm hỏng khởi động: bỏ qua index và dựa vào
            # kiểm tra ở tầng ứng dụng (add_event / load_excel).
            log.warning(
                "Không tạo được unique index chống trùng lịch vì database đã có "
                "bản ghi trùng; tiếp tục với kiểm tra ở tầng ứng dụng.",
                exc_info=True,
            )
        conn.commit()
    finally:
        conn.close()
    db.init_reminder_log(db_path)


def _is_blank_value(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _parse_remind_min(value, *, default: int | None = None) -> int:
    """Kiểm tra ``remind_min`` là số nguyên trong ``0..MAX_REMIND_MIN``."""
    if default is not None and _is_blank_value(value):
        return default
    if isinstance(value, bool):
        raise ValueError("thời gian nhắc trước không hợp lệ")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("thời gian nhắc trước phải là số nguyên")
        remind = int(value)
    else:
        try:
            remind = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("thời gian nhắc trước không hợp lệ") from exc
    if not (0 <= remind <= MAX_REMIND_MIN):
        raise ValueError(
            f"thời gian nhắc trước phải nằm trong khoảng 0..{MAX_REMIND_MIN} phút"
        )
    return remind


def _fold_ascii(text: str) -> str:
    """Chuẩn hóa không dấu + chữ thường (dùng chung cho parse giờ/ngày)."""
    chars: list[str] = []
    for piece in unicodedata.normalize("NFD", text):
        if unicodedata.category(piece) == "Mn":
            continue
        chars.append(piece.replace("đ", "d").replace("Đ", "D"))
    return "".join(chars).casefold()


def _to_24h(hour: int, period: str | None) -> int | None:
    """Đổi giờ kèm buổi tiếng Việt/AM-PM sang 24h; trả ``None`` nếu mâu thuẫn buổi."""
    if hour < 0 or hour > 23:
        return None
    if not period:
        return hour
    p = _fold_ascii(period).strip()
    if p == "am":
        if not (1 <= hour <= 12):
            return None
        return 0 if hour == 12 else hour
    if p == "pm":
        if not (1 <= hour <= 12):
            return None
        return 12 if hour == 12 else hour + 12
    if p == "sang":
        if not (0 <= hour <= 12):
            return None
        return 0 if hour == 12 else hour
    if p == "trua":
        if 11 <= hour <= 14:
            return hour
        if 1 <= hour <= 2:
            return hour + 12
        return None
    if p == "chieu":
        if 1 <= hour <= 6:
            return hour + 12
        if 12 <= hour <= 18:
            return hour
        return None
    if p == "toi":
        if 6 <= hour <= 11:
            return hour + 12
        if 18 <= hour <= 23:
            return hour
        return None
    if p == "dem":
        if hour == 12:
            return 0
        if 0 <= hour <= 4:
            return hour
        if 9 <= hour <= 11:
            return hour + 12
        if 21 <= hour <= 23:
            return hour
        return None
    return None


def normalize_date_str(value) -> str | None:
    """Chuẩn hóa ngày (``YYYY-MM-DD``, ``DD/MM/YYYY``, ``DD-MM-YYYY``, ``date``) thành ``YYYY-MM-DD``.

    Trả về ``None`` nếu ngày không tồn tại (vd ``2026-02-30``, ``31/04/2026``).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    iso_m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if iso_m:
        y, m, d = map(int, iso_m.groups())
    else:
        dmy_m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
        if not dmy_m:
            return None
        d, m, y = map(int, dmy_m.groups())
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def normalize_time_str(value) -> str | None:
    """Nguồn chuẩn duy nhất chuẩn hóa giờ về ``HH:MM`` (00:00–23:59).

    Hỗ trợ ``datetime``/``time``, số serial Excel ``[0, 1)``, ``8:5``, ``08:05``,
    ``8h``, ``8g30``, ``8h30 tối``, ``12h trưa``, ``12h đêm``, ``7h sáng``,
    ``13h chiều``. Trả ``None`` nếu giờ rác hoặc mâu thuẫn buổi.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (datetime, dt_time)):
        return f"{value.hour:02d}:{value.minute:02d}"
    if isinstance(value, (int, float)):
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            return None
        if 0 <= fraction < 1:
            minutes = int(round(fraction * 24 * 60)) % (24 * 60)
            return f"{minutes // 60:02d}:{minutes % 60:02d}"
        return None

    text = str(value).strip().strip(",;")
    if not text or text.startswith("-") or text.lower() in {"none", "nan", "null"}:
        return None
    if re.fullmatch(r"\d*\.\d+", text):
        try:
            fraction = float(text)
        except (TypeError, ValueError):
            return None
        if 0 <= fraction < 1:
            minutes = int(round(fraction * 24 * 60)) % (24 * 60)
            return f"{minutes // 60:02d}:{minutes % 60:02d}"
        return None

    iso_dt = re.fullmatch(r"\d{4}-\d{2}-\d{2}[T\s]+(.+)", text)
    if iso_dt:
        text = iso_dt.group(1).strip()

    folded = re.sub(r"\s+", " ", _fold_ascii(text)).strip()

    colon_match = re.fullmatch(
        r"(\d{1,2})\s*:\s*(\d{1,2})(?:\s*:\s*(\d{1,2}))?(?:\s*(sang|trua|chieu|toi|dem|am|pm))?",
        folded,
    )
    if colon_match:
        hour = _to_24h(int(colon_match.group(1)), colon_match.group(4))
        minute = int(colon_match.group(2))
        second = int(colon_match.group(3)) if colon_match.group(3) is not None else 0
        if hour is not None and 0 <= minute <= 59 and 0 <= second <= 59:
            return f"{hour:02d}:{minute:02d}"
        return None

    hm_match = re.fullmatch(
        r"(\d{1,2})\s*(?:h|g|gio)\s*(?:(\d{1,2})\s*(?:p|phut)?)?(?:\s*(sang|trua|chieu|toi|dem|am|pm))?",
        folded,
    )
    if hm_match:
        hour = _to_24h(int(hm_match.group(1)), hm_match.group(3))
        minute = int(hm_match.group(2) or 0)
        if hour is not None and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"
        return None

    period_match = re.fullmatch(
        r"(\d{1,2})\s*(sang|trua|chieu|toi|dem|am|pm)",
        folded,
    )
    if period_match:
        hour = _to_24h(int(period_match.group(1)), period_match.group(2))
        if hour is not None:
            return f"{hour:02d}:00"
        return None

    return None


_normalize_time = normalize_time_str


def normalize_quiet_hour(value) -> str | None:
    """Chuẩn hóa mốc Giờ yên tĩnh (nhận cả ``int`` 0..23 cũ lẫn chuỗi ``HH:MM``).

    Trả về ``HH:MM`` hoặc ``None`` nếu giá trị rác (``bool``, ``<0``, ``>=24``,
    ``25:00``, ``12:99``...).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        if 0 <= value <= 23:
            return f"{value:02d}:00"
        return None
    if isinstance(value, float):
        if value.is_integer() and 0 <= int(value) <= 23:
            return f"{int(value):02d}:00"
        return None
    text = str(value).strip()
    if re.fullmatch(r"\d{1,2}", text):
        hour = int(text)
        return f"{hour:02d}:00" if 0 <= hour <= 23 else None
    return normalize_time_str(value)


def is_quiet_hours(
    now: datetime | None = None,
    *,
    start="23:00",
    end="07:00",
    enabled: bool = True,
) -> bool:
    """Kiểm tra ``now`` có nằm trong khung Giờ yên tĩnh ``[start, end)`` không.

    Hỗ trợ cả khung trong ngày (``12:00``→``13:30``) và khung qua nửa đêm
    (``22:30``→``07:00``). Trả ``False`` an toàn nếu tắt, ``start == end``,
    hoặc mốc giờ không hợp lệ.
    """
    if not enabled:
        return False
    start_norm = normalize_quiet_hour(start)
    end_norm = normalize_quiet_hour(end)
    if start_norm is None or end_norm is None or start_norm == end_norm:
        return False
    start_m = int(start_norm[:2]) * 60 + int(start_norm[3:5])
    end_m = int(end_norm[:2]) * 60 + int(end_norm[3:5])
    local_now = _coerce_local_naive(now)
    cur_m = local_now.hour * 60 + local_now.minute
    if start_m < end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def _event_key(title: str, weekday: int, start_time: str) -> tuple[str, int, str]:
    """Khóa nhận diện trùng: tên đã chuẩn hóa + thứ + giờ đã chuẩn hóa."""
    clean = re.sub(r"\s+", " ", str(title or "")).strip().casefold()
    try:
        weekday_int = int(weekday)
    except (TypeError, ValueError):
        weekday_int = -1
    start = _normalize_time(start_time) or str(start_time or "").strip()
    return clean, weekday_int, start


def _parse_weekday(value) -> int:
    """Đọc thứ từ ô Excel (chữ có/không dấu hoặc số 2..8). Trả -1 nếu sai."""
    if value is None or isinstance(value, bool):
        return -1
    if isinstance(value, (int, float)):
        try:
            number = int(value)
        except (TypeError, ValueError):
            return -1
        return WEEKDAYS.get(str(number), -1)
    text = unicodedata.normalize("NFC", str(value))
    text = re.sub(r"\s+", " ", text.strip()).strip(" .,:;-").casefold()
    return WEEKDAYS.get(text, -1)


def _collect_excel_rows(workbook, stats: ExcelImportStats) -> list[dict]:
    """Đọc hai sheet và khử trùng nội bộ file. Không ghi database."""
    desired: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    for sheet_name, kind in (("Lich_hoc", "hoc"), ("Lich_lam", "lam")):
        if sheet_name not in getattr(workbook, "sheetnames", []):
            continue
        sheet = workbook[sheet_name]
        for row_idx, row in enumerate(
            sheet.iter_rows(min_row=2, values_only=True), start=2
        ):
            if not row or all(
                cell is None or str(cell).strip() == "" for cell in row
            ):
                continue
            stats.total_rows += 1
            try:
                title = str(row[0]).strip() if len(row) > 0 and row[0] is not None else ""
                if not title:
                    stats.invalid_rows += 1
                    stats.warnings.append(
                        f"{sheet_name} dòng {row_idx}: thiếu tên sự kiện"
                    )
                    continue
                weekday = _parse_weekday(row[1]) if len(row) > 1 else -1
                if weekday < 0:
                    stats.invalid_rows += 1
                    stats.warnings.append(
                        f"{sheet_name} dòng {row_idx}: thứ không hợp lệ "
                        f"({row[1] if len(row) > 1 else None!r})"
                    )
                    continue
                raw_start = row[2] if len(row) > 2 else None
                start = _normalize_time(raw_start)
                if start is None:
                    stats.invalid_rows += 1
                    stats.warnings.append(
                        f"{sheet_name} dòng {row_idx}: giờ bắt đầu không hợp lệ ({raw_start!r})"
                    )
                    continue
                raw_end = row[3] if len(row) > 3 else None
                if _is_blank_value(raw_end):
                    end = ""
                else:
                    end = _normalize_time(raw_end)
                    if end is None:
                        stats.invalid_rows += 1
                        stats.warnings.append(
                            f"{sheet_name} dòng {row_idx}: giờ kết thúc không hợp lệ ({raw_end!r})"
                        )
                        continue
                    if end <= start:
                        stats.invalid_rows += 1
                        stats.warnings.append(
                            f"{sheet_name} dòng {row_idx}: giờ kết thúc ({end}) "
                            f"phải lớn hơn giờ bắt đầu ({start})"
                        )
                        continue
                location = str(row[4]).strip() if len(row) > 4 and row[4] else ""
                raw_remind = row[5] if len(row) > 5 else None
                try:
                    remind = _parse_remind_min(raw_remind, default=15)
                except ValueError as exc:
                    stats.invalid_rows += 1
                    stats.warnings.append(
                        f"{sheet_name} dòng {row_idx}: {exc} ({raw_remind!r})"
                    )
                    continue
            except Exception as exc:
                stats.invalid_rows += 1
                stats.warnings.append(
                    f"{sheet_name} dòng {row_idx}: lỗi đọc dòng ({exc})"
                )
                log.debug("Bỏ qua dòng Excel lỗi", exc_info=True)
                continue

            key = _event_key(title, weekday, start)
            if key in seen:
                stats.duplicate_rows += 1
                continue
            seen.add(key)
            stats.valid_rows += 1
            desired.append(
                {
                    "title": re.sub(r"\s+", " ", title).strip(),
                    "kind": kind,
                    "weekday": weekday,
                    "start_time": start,
                    "end_time": end,
                    "location": location,
                    "remind_min": remind,
                }
            )
    return desired


def _row_differs(row: sqlite3.Row, item: dict) -> bool:
    return any(
        (
            str(row["title"] or "") != item["title"],
            str(row["kind"] or "") != item["kind"],
            _normalize_time(row["start_time"]) != item["start_time"],
            str(row["end_time"] or "") != item["end_time"],
            str(row["location"] or "") != item["location"],
            int(row["remind_min"] or 0) != item["remind_min"],
        )
    )


def load_excel(
    excel_path: Path | None = None,
    db_path: Path | None = None,
    *,
    return_stats: bool = False,
):
    """Nạp/sync lịch từ Excel, khử trùng và giữ nguyên sự kiện manual.

    Trả về số sự kiện hợp lệ duy nhất trong file (tương thích API cũ), hoặc
    ``ExcelImportStats`` nếu ``return_stats=True``.

    ID của sự kiện Excel không đổi khi file không đổi, nhờ vậy lịch sử nhắc
    (``reminder_sent_log``) vẫn khớp sau khi khởi động lại Berry.
    """
    path = Path(excel_path or config.EXCEL_PATH)
    stats = ExcelImportStats()
    if not path.is_file():
        log.info("Không có file Excel: %s", path)
        return stats if return_stats else 0
    try:
        import openpyxl
    except ImportError:
        log.warning("Chưa cài openpyxl, bỏ qua nạp Excel.")
        stats.ok = False
        stats.error = "missing openpyxl"
        return stats if return_stats else 0

    init_db(db_path)
    workbook = None
    try:
        workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
        desired = _collect_excel_rows(workbook, stats)
    except Exception as exc:
        stats.ok = False
        stats.error = str(exc)
        log.exception("Đọc file Excel thất bại")
        return stats if return_stats else 0
    finally:
        close = getattr(workbook, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                log.debug("Không đóng được workbook Excel %s", path, exc_info=True)

    try:
        with db.write_transaction(db_path) as conn:
            existing = conn.execute(
                """SELECT id, title, kind, weekday, start_time, end_time,
                          location, remind_min
                   FROM events WHERE source = 'excel'"""
            ).fetchall()

            # Bảo vệ dữ liệu: file Excel hỏng/đổi tên sheet/bị làm rỗng không
            # được phép xoá sạch lịch Excel đang có. Chỉ đồng bộ khi file thực
            # sự đọc được ít nhất một dòng hợp lệ.
            if not stats.valid_rows and existing:
                stats.ok = False
                stats.error = (
                    "Không tìm thấy dòng lịch hợp lệ trong Excel; giữ nguyên "
                    f"{len(existing)} lịch cũ để tránh mất dữ liệu."
                )
                log.warning("Bỏ qua đồng bộ Excel %s: %s", path, stats.error)
                return stats if return_stats else stats.valid_rows

            protected_keys: set[tuple[str, int, str]] = set()
            for row in conn.execute(
                """SELECT title, weekday, start_time
                   FROM events WHERE source IS NULL OR source <> 'excel'"""
            ).fetchall():
                protected_keys.add(
                    _event_key(row["title"], row["weekday"], row["start_time"])
                )

            existing_by_key: dict[tuple[str, int, str], sqlite3.Row] = {}
            stale_ids: list[int] = []
            for row in existing:
                key = _event_key(row["title"], row["weekday"], row["start_time"])
                if key in existing_by_key:
                    stale_ids.append(int(row["id"]))
                else:
                    existing_by_key[key] = row

            for item in desired:
                key = _event_key(item["title"], item["weekday"], item["start_time"])
                if key in protected_keys:
                    # Đã có lịch manual cùng tên/thứ/giờ: không tạo bản ghi
                    # Excel trùng, và dọn bản ghi Excel trùng còn sót lại.
                    stats.skipped_manual_duplicates += 1
                    stale = existing_by_key.pop(key, None)
                    if stale is not None:
                        stale_ids.append(int(stale["id"]))
                    continue
                row = existing_by_key.pop(key, None)
                if row is None:
                    conn.execute(
                        """INSERT INTO events
                           (title, kind, weekday, start_time, end_time, location,
                            remind_min, source)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 'excel')""",
                        (
                            item["title"],
                            item["kind"],
                            item["weekday"],
                            item["start_time"],
                            item["end_time"],
                            item["location"],
                            item["remind_min"],
                        ),
                    )
                    stats.added += 1
                elif _row_differs(row, item):
                    conn.execute(
                        """UPDATE events
                           SET title = ?, kind = ?, start_time = ?, end_time = ?,
                               location = ?, remind_min = ?
                           WHERE id = ? AND source = 'excel'""",
                        (
                            item["title"],
                            item["kind"],
                            item["start_time"],
                            item["end_time"],
                            item["location"],
                            item["remind_min"],
                            int(row["id"]),
                        ),
                    )
                    stats.updated += 1
                else:
                    stats.unchanged += 1

            stale_ids.extend(int(row["id"]) for row in existing_by_key.values())
            if stale_ids:
                placeholders = ",".join("?" for _ in stale_ids)
                cursor = conn.execute(
                    f"DELETE FROM events WHERE source = 'excel' "
                    f"AND id IN ({placeholders})",
                    stale_ids,
                )
                stats.removed = max(0, int(cursor.rowcount))
    except Exception as exc:
        stats.ok = False
        stats.error = str(exc)
        log.exception("Nạp Excel thất bại")
        return stats if return_stats else 0

    log.info(
        "Excel: đọc %d dòng, hợp lệ %d, trùng %d, lỗi %d, thêm %d, "
        "cập nhật %d, giữ nguyên %d, bỏ qua trùng manual %d, xóa %d.",
        stats.total_rows,
        stats.valid_rows,
        stats.duplicate_rows,
        stats.invalid_rows,
        stats.added,
        stats.updated,
        stats.unchanged,
        stats.skipped_manual_duplicates,
        stats.removed,
    )
    return stats if return_stats else stats.valid_rows


def today_events(now: datetime | None = None, db_path: Path | None = None) -> list[dict]:
    now = _coerce_local_naive(now)
    try:
        with db.managed_connection(db_path, read_only=True) as conn:
            rows = conn.execute(
                """SELECT id, title, kind, start_time, end_time, location,
                          remind_min, source
                   FROM events WHERE weekday = ? ORDER BY start_time""",
                (now.weekday(),),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return []
        log.exception("Đọc lịch thất bại")
        return []
    except sqlite3.Error:
        log.exception("Đọc lịch thất bại")
        return []
    return [dict(row) for row in rows]


def next_event_today(
    now: datetime | None = None, db_path: Path | None = None
) -> dict | None:
    now = _coerce_local_naive(now)
    for event in today_events(now, db_path):
        normalized = normalize_time_str(event.get("start_time"))
        if normalized is None:
            continue
        hour, minute = int(normalized[:2]), int(normalized[3:5])
        start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if start > now:
            return event
    return None


def format_schedule(now: datetime | None = None, db_path: Path | None = None) -> str:
    """Chuỗi lịch hôm nay để đưa vào system prompt của LLM."""
    events = today_events(now, db_path)
    if not events:
        return "Hôm nay không có lịch nào."
    lines = []
    for event in events:
        line = f"- {event['title']} lúc {event['start_time']}"
        if event.get("end_time"):
            line += f" đến {event['end_time']}"
        if event.get("location"):
            line += f" tại {event['location']}"
        lines.append(line)
    return "\n".join(lines)


def add_event(
    title: str,
    weekday: int,
    start_time: str,
    *,
    end_time: str = "",
    location: str = "",
    remind_min: int = 15,
    kind: str = "",
    source: str = "manual",
    db_path: Path | None = None,
) -> int:
    """Thêm một sự kiện sau khi đã kiểm tra dữ liệu. Trả về ID mới."""
    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
    if not clean_title:
        raise ValueError("tên sự kiện rỗng")
    try:
        weekday_int = int(weekday)
    except (TypeError, ValueError) as exc:
        raise ValueError("thứ không hợp lệ") from exc
    if not 0 <= weekday_int <= 6:
        raise ValueError("thứ không hợp lệ")
    start = _normalize_time(start_time)
    if start is None:
        raise ValueError("giờ bắt đầu không hợp lệ (cần trong khoảng 00:00–23:59)")
    if _is_blank_value(end_time):
        end = ""
    else:
        end = _normalize_time(end_time)
        if end is None:
            raise ValueError("giờ kết thúc không hợp lệ (cần trong khoảng 00:00–23:59)")
        if end <= start:
            raise ValueError("giờ kết thúc phải lớn hơn giờ bắt đầu")
    remind = _parse_remind_min(remind_min)

    init_db(db_path)
    key = _event_key(clean_title, weekday_int, start)
    with db.write_transaction(db_path) as conn:
        for row in conn.execute(
            "SELECT title, weekday, start_time FROM events WHERE weekday = ?",
            (weekday_int,),
        ).fetchall():
            if _event_key(row["title"], row["weekday"], row["start_time"]) == key:
                raise ValueError("lịch đã tồn tại")
        try:
            cursor = conn.execute(
                """INSERT INTO events
                   (title, kind, weekday, start_time, end_time, location,
                    remind_min, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    clean_title,
                    str(kind or ""),
                    weekday_int,
                    start,
                    end,
                    str(location or "").strip(),
                    remind,
                    str(source or "manual"),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("lịch đã tồn tại") from exc
        return int(cursor.lastrowid)


def event_exists(
    title: str,
    weekday: int,
    start_time: str,
    db_path: Path | None = None,
) -> bool:
    """Kiểm tra trùng lịch (mọi nguồn) trước khi ghi từ chat."""
    key = _event_key(title, weekday, start_time)
    try:
        with db.managed_connection(db_path, read_only=True) as conn:
            rows = conn.execute(
                "SELECT title, weekday, start_time FROM events WHERE weekday = ?",
                (int(weekday),),
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return False
        raise
    except sqlite3.Error:
        log.exception("Kiểm tra trùng lịch thất bại")
        return False
    for row in rows:
        if _event_key(row["title"], row["weekday"], row["start_time"]) == key:
            return True
    return False



_ADD_PREFIX_RE = re.compile(
    r"^(?:(?:hay|lam on|giup minh|cho minh|minh|toi|ban co the|co the|ban)\s+)*"
    r"(?:them|tao|dat|len|ghi)\b"
)
_ADD_WANT_RE = re.compile(r"\b(?:muon|can)\s+(?:them|tao|dat|len|ghi)\b")
_LICH_RE = re.compile(r"\blich\b")
_WEEKDAY_RE = re.compile(
    r"\b(?:thu\s*(?:2|3|4|5|6|7|hai|ba|tu|nam|sau|bay)|chu\s*nhat|cn)\b"
)
_BAD_WEEKDAY_RE = re.compile(r"\bthu\s+(\d{1,2})\b")

_WEEKDAY_MAP = {
    "thu 2": 0,
    "thu hai": 0,
    "thu 3": 1,
    "thu ba": 1,
    "thu 4": 2,
    "thu tu": 2,
    "thu 5": 3,
    "thu nam": 3,
    "thu 6": 4,
    "thu sau": 4,
    "thu 7": 5,
    "thu bay": 5,
    "chu nhat": 6,
    "cn": 6,
}

_DATE_RE = re.compile(
    r"(?<!\d)(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{4})(?!\d)"
)

_TIME_PATTERNS = [
    ("colon", re.compile(r"(?<![\d-])(-?\d{1,2})\s*:\s*(\d{1,2})(?!\d)")),
    (
        "hm",
        re.compile(
            r"(?<![\d-])(-?\d{1,2})\s*(?:h(?=\d)|h\b|g(?=\d)|g\b|gio\b)\s*(\d{1,2})?(?!\d)"
        ),
    ),
    (
        "period",
        re.compile(r"(?<![\d-])(-?\d{1,2})\s*(sang|chieu|toi|dem|trua|am|pm)\b"),
    ),
    ("luc", re.compile(r"\bluc\s+(-?\d{1,2})\b")),
]
_PERIOD_RE = re.compile(r"\s*(?:phut\s*)?(sang|chieu|toi|dem|trua|am|pm)\b")

_AFFIRM_RE = re.compile(
    r"^(?:xac nhan|dong y|dung roi|ok|oke|okay|uh|u|um|vang|phai|yes|chuan|chinh xac)\b"
)
_REJECT_RE = re.compile(
    r"^(?:huy|tu choi|dung them|khong them|khong dong y|dung lai|stop)\b"
)

_MISSING_LABELS = {
    "title": "tên sự kiện",
    "weekday": "thứ",
    "time": "giờ bắt đầu",
}


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """Chuẩn hóa không dấu + casefold, kèm bản đồ chỉ số về chuỗi gốc."""
    chars: list[str] = []
    index_map: list[int] = []
    for index, char in enumerate(text):
        for piece in unicodedata.normalize("NFD", char):
            if unicodedata.category(piece) == "Mn":
                continue
            piece = piece.replace("đ", "d").replace("Đ", "D")
            for folded_char in piece.casefold():
                chars.append(folded_char)
                index_map.append(index)
    return "".join(chars), index_map


def _fold(text: str) -> str:
    return _fold_with_map(text)[0]


def _compact(text: str) -> str:
    return text.strip(" \t\r\n.,!?;:…")


def _find_weekday(folded: str):
    """Trả ``(weekday, start, end, invalid)`` hoặc ``None``."""
    match = _WEEKDAY_RE.search(folded)
    if match:
        key = re.sub(r"\s+", " ", match.group(0)).strip()
        weekday = _WEEKDAY_MAP.get(key, -1)
        if weekday >= 0:
            return weekday, match.start(), match.end(), False
    bad = _BAD_WEEKDAY_RE.search(folded)
    if bad:
        return None, bad.start(), bad.end(), True
    return None


def _find_date(folded: str):
    """Tìm ngày dạng ``YYYY-MM-DD`` hoặc ``DD/MM/YYYY``; trả ``(weekday, start, end, invalid)``."""
    match = _DATE_RE.search(folded)
    if not match:
        return None
    iso = normalize_date_str(match.group(1))
    if iso is None:
        return None, match.start(), match.end(), True
    return date.fromisoformat(iso).weekday(), match.start(), match.end(), False


def _find_time(folded: str) -> dict | None:
    """Tìm giờ bắt đầu qua ``normalize_time_str``; trả dict có ``start`` và ``invalid``."""
    matches: list[tuple[str, re.Match[str]]] = []
    for kind, pattern in _TIME_PATTERNS:
        for match in pattern.finditer(folded):
            matches.append((kind, match))
    if not matches:
        return None

    marker_start = min(match.start() for _, match in matches)
    priority = {"colon": 0, "hm": 1, "period": 2, "luc": 3}
    kind, match = min(matches, key=lambda item: (priority[item[0]], item[1].start()))

    end_pos = match.end()
    if kind in {"colon", "hm"}:
        token = match.group(0)
        period_match = _PERIOD_RE.match(folded[end_pos : end_pos + 16])
        if period_match:
            token = f"{token} {period_match.group(1)}"
            end_pos += period_match.end()
    elif kind == "period":
        token = match.group(0)
    else:
        raw_hour = match.group(1)
        period_match = _PERIOD_RE.match(folded[end_pos : end_pos + 16])
        if period_match:
            token = f"{raw_hour} {period_match.group(1)}"
            end_pos += period_match.end()
        else:
            token = f"{raw_hour}:00"

    normalized = normalize_time_str(token)
    if normalized is None:
        return {"start": marker_start, "end": end_pos, "invalid": True}
    return {
        "start": marker_start,
        "end": end_pos,
        "hour": int(normalized[:2]),
        "minute": int(normalized[3:5]),
        "invalid": False,
    }


def _time_text(hour: int, minute: int) -> str:
    return f"{hour:02d}:{minute:02d}"


def _extract_title(
    original: str,
    folded: str,
    index_map: list[int],
    start: int,
    end: int,
) -> tuple[str, str]:
    """Cắt tiêu đề từ vùng folded, trả ``(title, kind)`` giữ nguyên dấu gốc."""
    if end <= start:
        return "", ""
    slice_ = folded[start:end]
    lead = len(slice_) - len(slice_.lstrip())
    slice_ = slice_.lstrip()
    start += lead
    slice_ = slice_.rstrip(" \t\r\n,.;:-")
    if not slice_:
        return "", ""
    end = start + len(slice_)

    kind = ""
    for prefix, prefix_kind in (
        ("hoc tap", "hoc"),
        ("hoc", "hoc"),
        ("lam viec", "lam"),
        ("lam", "lam"),
        ("ca nhan", ""),
    ):
        if slice_ == prefix:
            kind = prefix_kind
            break
        if not slice_.startswith(prefix + " "):
            continue
        rest = slice_[len(prefix) :].lstrip()
        if rest:
            kind = prefix_kind
            start += len(prefix) + (len(slice_[len(prefix) :]) - len(rest))
            slice_ = rest
            end = start + len(slice_)
        break

    if end <= start or start >= len(index_map):
        return "", kind
    orig_start = index_map[start]
    orig_end = index_map[min(end - 1, len(index_map) - 1)] + 1
    title = original[orig_start:orig_end].strip(" \t\r\n,.;:-")
    return title, kind


def parse_schedule_request(text: str) -> dict | None:
    """Phân tích yêu cầu thêm lịch. Trả ``None`` nếu không phải lệnh thêm lịch."""
    if not isinstance(text, str) or not text.strip():
        return None
    original = text.strip()
    folded, index_map = _fold_with_map(original)
    add_match = _ADD_PREFIX_RE.search(folded) or _ADD_WANT_RE.search(folded)
    if not add_match:
        return None
    lich_match = _LICH_RE.search(folded, add_match.end())
    if not lich_match:
        return None
    lich_end = lich_match.end()

    weekday_info = _find_weekday(folded)
    date_info = _find_date(folded)
    time_info = _find_time(folded)

    markers: list[int] = []
    if weekday_info and weekday_info[1] >= lich_end:
        markers.append(weekday_info[1])
    if date_info and date_info[1] >= lich_end:
        markers.append(date_info[1])
    if time_info and time_info["start"] >= lich_end:
        markers.append(time_info["start"])
    for match in re.finditer(r"\b(?:vao|ngay|luc|tu|den)\b", folded[lich_end:]):
        pos = lich_end + match.start()
        tail = folded[pos : pos + 30]
        word = match.group(0)
        if word == "luc":
            markers.append(pos)
        elif word == "ngay" and re.match(r"ngay\s+\d", tail):
            markers.append(pos)
        elif word == "vao" and re.match(
            r"vao\s+(?:ngay\s+)?(?:thu|chu nhat|cn|luc|\d)", tail
        ):
            markers.append(pos)
        elif word in {"tu", "den"} and re.match(r"(?:tu|den)\s+-?\d", tail):
            markers.append(pos)

    end = min(markers) if markers else len(folded)
    title, kind = _extract_title(original, folded, index_map, lich_end, end)

    weekday = None
    weekday_invalid = False
    date_invalid = False
    if weekday_info:
        if weekday_info[0] is not None:
            weekday = weekday_info[0]
        else:
            weekday_invalid = bool(weekday_info[3])
    if date_info:
        if date_info[3]:
            date_invalid = True
        elif weekday is None and date_info[0] is not None:
            weekday = date_info[0]

    start_time = None
    time_invalid = False
    if time_info:
        if time_info.get("invalid"):
            time_invalid = True
        else:
            start_time = _time_text(time_info["hour"], time_info["minute"])

    result = {
        "action": "add",
        "title": title,
        "kind": kind,
        "weekday": weekday,
        "start_time": start_time,
        "weekday_invalid": weekday_invalid,
        "date_invalid": date_invalid,
        "time_invalid": time_invalid,
        "missing": [],
        "raw": original,
    }
    result["missing"] = _missing_fields(result)
    return result


def _missing_fields(draft: dict) -> list[str]:
    missing: list[str] = []
    if not draft.get("title"):
        missing.append("title")
    if draft.get("weekday") is None:
        missing.append("weekday")
    if not draft.get("start_time"):
        missing.append("time")
    return missing


def _is_affirmation(folded: str) -> bool:
    compact = _compact(folded)
    if compact in {
        "duoc",
        "duoc roi",
        "dung roi",
        "xac nhan",
        "dong y",
        "ok",
        "oke",
        "okay",
        "uh",
        "u",
        "um",
        "vang",
        "phai",
        "yes",
        "chuan",
    }:
        return True
    return bool(_AFFIRM_RE.match(compact))


def _is_rejection(folded: str) -> bool:
    compact = _compact(folded)
    if compact in {
        "huy",
        "thoi",
        "bo",
        "bo qua",
        "tu choi",
        "dung them",
        "khong them",
        "khong dong y",
        "dung lai",
        "no",
        "stop",
    }:
        return True
    return bool(_REJECT_RE.match(compact))


def _split_missing_text(missing: list[str]) -> str:
    return ", ".join(_MISSING_LABELS[key] for key in missing)


class ScheduleCommandHandler:
    """Quản lý vòng đời yêu cầu thêm lịch qua chat.

    Trạng thái chờ chỉ nằm trong RAM và tự hết hạn sau 10 phút. Cố ý không lưu
    xuống đĩa: khởi động lại Berry sẽ hủy bản nháp, tránh việc một câu "ừ" sau
    đó vô tình ghi lịch mà người dùng không còn nhớ ngữ cảnh.
    """

    PENDING_TTL = timedelta(minutes=10)

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path
        self._draft: dict | None = None
        self._expires_at: datetime | None = None

    @property
    def pending(self) -> bool:
        return self._draft is not None

    def clear(self) -> None:
        self._draft = None
        self._expires_at = None

    def _expire(self, now: datetime) -> None:
        if self._draft is not None and self._expires_at is not None:
            if now >= self._expires_at:
                self.clear()

    @staticmethod
    def _reply(emotion: str, text: str) -> dict:
        return {"action": "reply", "emotion": emotion, "reply": text}

    def _ask(self) -> dict:
        assert self._draft is not None
        self._draft["missing"] = _missing_fields(self._draft)
        missing = self._draft["missing"]
        if self._draft.get("date_invalid"):
            return self._reply(
                "quan_tam",
                "Ngày bạn nhập không hợp lệ hoặc không tồn tại. Bạn kiểm tra lại ngày giúp mình nhé.",
            )
        if self._draft.get("weekday_invalid") and "weekday" in missing:
            return self._reply(
                "quan_tam",
                "Thứ bạn nhập chưa hợp lệ. Bạn dùng Thứ 2 đến Thứ 7 hoặc Chủ nhật nhé.",
            )
        if self._draft.get("time_invalid") and "time" in missing:
            return self._reply(
                "quan_tam",
                "Giờ bạn nhập chưa hợp lệ. Bạn cho mình giờ từ 00:00 đến 23:59 nhé.",
            )
        if missing:
            return self._reply(
                "quan_tam",
                f"Mình cần thêm {_split_missing_text(missing)} để lên lịch. "
                "Bạn cho mình biết nhé?",
            )
        label = _WEEKDAY_LABELS.get(self._draft["weekday"], "ngày đã chọn")
        return self._reply(
            "quan_tam",
            f"Bạn muốn thêm lịch {self._draft['title']} vào {label} "
            f"lúc {self._draft['start_time']}. Bạn xác nhận chứ?",
        )

    def _confirm(self) -> dict:
        assert self._draft is not None
        self._draft["missing"] = _missing_fields(self._draft)
        if self._draft.get("date_invalid") or self._draft["missing"]:
            return self._ask()

        title = self._draft["title"]
        weekday = int(self._draft["weekday"])
        start_time = self._draft["start_time"]
        kind = self._draft.get("kind") or ""
        label = _WEEKDAY_LABELS.get(weekday, "ngày đã chọn")
        if event_exists(title, weekday, start_time, self._db_path):
            self.clear()
            return self._reply(
                "quan_tam",
                f"Lịch {title} vào {label} lúc {start_time} đã có trong danh sách rồi, "
                "mình không thêm trùng.",
            )
        try:
            add_event(
                title,
                weekday,
                start_time,
                kind=kind,
                source="manual",
                db_path=self._db_path,
            )
        except Exception:
            log.exception("Không thêm được lịch từ chat")
            return self._reply(
                "lo_lang", "Mình chưa lưu được lịch, bạn thử xác nhận lại nhé."
            )
        self.clear()
        return self._reply(
            "vui", f"Đã thêm lịch {title} vào {label} lúc {start_time}."
        )

    def _apply_edit(self, raw: str) -> bool:
        assert self._draft is not None
        folded = _fold(raw)
        weekday_info = _find_weekday(folded)
        date_info = _find_date(folded)
        time_info = _find_time(folded)
        changed = False
        if weekday_info:
            if weekday_info[0] is not None:
                self._draft["weekday"] = weekday_info[0]
                self._draft["weekday_invalid"] = False
                self._draft["date_invalid"] = False
                changed = True
            elif weekday_info[3]:
                self._draft["weekday_invalid"] = True
                changed = True
        if date_info:
            if date_info[3]:
                self._draft["date_invalid"] = True
                changed = True
            elif date_info[0] is not None:
                self._draft["weekday"] = date_info[0]
                self._draft["date_invalid"] = False
                self._draft["weekday_invalid"] = False
                changed = True
        if time_info:
            if time_info.get("invalid"):
                self._draft["time_invalid"] = True
                self._draft["start_time"] = None
                changed = True
            else:
                self._draft["start_time"] = _time_text(
                    time_info["hour"], time_info["minute"]
                )
                self._draft["time_invalid"] = False
                changed = True
        if changed:
            self._draft["missing"] = _missing_fields(self._draft)
        return changed

    def _fill_collecting(self, raw: str) -> bool:
        assert self._draft is not None
        missing = _missing_fields(self._draft)
        if not missing:
            return False
        folded = _fold(raw)
        if self._apply_edit(raw):
            return True

        changed = False
        if "title" in missing:
            has_time_or_day = _find_weekday(folded) or _find_time(folded)
            if not has_time_or_day and "?" not in raw and len(raw) <= 80:
                title = re.sub(
                    r"^(?:ten|ten la|goi la|la)\s+",
                    "",
                    raw.strip(" \t\r\n,.;:-"),
                    flags=re.IGNORECASE,
                ).strip()
                if title:
                    self._draft["title"] = title
                    changed = True
        if changed:
            self._draft["missing"] = _missing_fields(self._draft)
        return changed

    def handle(self, text: str, now: datetime | None = None) -> dict | None:
        """Xử lý một lượt chat. Trả ``None`` để câu đó đi tiếp tới LLM."""
        if not isinstance(text, str) or not text.strip():
            return None
        now = _coerce_local_naive(now)
        self._expire(now)
        raw = text.strip()
        folded = _fold(raw)

        request = parse_schedule_request(raw)
        if request is not None:
            self._draft = request
            self._draft["missing"] = _missing_fields(self._draft)
            self._expires_at = now + self.PENDING_TTL
            return self._ask()

        if self._draft is None:
            return None

        if self._apply_edit(raw):
            self._expires_at = now + self.PENDING_TTL
            return self._ask()

        if _is_rejection(folded):
            self.clear()
            return self._reply("binh_thuong", "Mình đã hủy yêu cầu thêm lịch.")

        if _is_affirmation(folded):
            self._expires_at = now + self.PENDING_TTL
            return self._confirm()

        if self._draft.get("missing") and self._fill_collecting(raw):
            self._expires_at = now + self.PENDING_TTL
            return self._ask()

        return None


class ReminderWorker(QThread):
    """Kiểm tra lịch mỗi 15 giây và phát tín hiệu nhắc.

    - Nhắc trước giờ trong ``[start - remind_min, start)``.
    - Nhắc bù trong ``[start, start + SCHEDULER_CATCHUP_MINUTES]`` (mặc định
      720 phút = 12 giờ) nếu máy vừa thức dậy hoặc ứng dụng mở muộn.
    - Nếu có từ 2 lịch trở lên đã trôi qua trong ngày mà chưa nhắc, gộp thành
      một thông báo tổng kết duy nhất.
    - Ghi nhận đã nhắc vào SQLite (atomic) để không lặp sau restart. Nếu tầng
      hiển thị phát lại thất bại, UI gọi ``release_reminder`` để lần quét sau
      nhắc lại.
    """

    reminder = Signal(str)
    # Payload giàu ngữ cảnh cho tầng UI (event_id, trigger_date, items...).
    # Giữ ``reminder`` để tương thích với các kết nối cũ.
    reminder_event = Signal(object)

    def __init__(
        self,
        interval_ms: int = 15000,
        db_path: Path | None = None,
        parent=None,
        *,
        catchup_minutes: int | None = None,
        summary_min_events: int = SUMMARY_MIN_EVENTS,
    ) -> None:
        super().__init__(parent)
        self._interval_ms = max(1000, int(interval_ms))
        self._stop = threading.Event()
        self._sent: set[tuple[int, str]] = set()
        self._day: date | None = None
        self._db_path = db_path
        raw_catchup = (
            catchup_minutes
            if catchup_minutes is not None
            else getattr(config, "SCHEDULER_CATCHUP_MINUTES", CATCH_UP_MINUTES)
        )
        try:
            self._catchup_minutes = max(0, int(raw_catchup))
        except (TypeError, ValueError):
            self._catchup_minutes = CATCH_UP_MINUTES
        try:
            self._summary_min_events = max(1, int(summary_min_events))
        except (TypeError, ValueError):
            self._summary_min_events = SUMMARY_MIN_EVENTS
        try:
            init_db(db_path)
        except Exception:
            log.exception("Không khởi tạo được database nhắc lịch")

    @property
    def catchup_minutes(self) -> int:
        return self._catchup_minutes

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:  # noqa: D401 - Qt API
        while not self._stop.is_set():
            try:
                self.check()
            except Exception:
                log.exception("Lỗi kiểm tra lịch")
            self._stop.wait(self._interval_ms / 1000.0)

    def _emit(self, message: str) -> None:
        self.reminder.emit(message)

    def _already_sent(self, event_id: int, trigger_date: str) -> bool:
        key = (int(event_id), str(trigger_date))
        if key in self._sent:
            return True
        try:
            return db.reminder_was_sent(event_id, trigger_date, self._db_path)
        except Exception:
            log.debug(
                "Không đọc được reminder_sent_log cho sự kiện %s ngày %s",
                event_id,
                trigger_date,
                exc_info=True,
            )
            return False

    def _release_items(self, items: list[dict]) -> None:
        for item in items:
            event_id = item.get("event_id")
            trigger_date = item.get("trigger_date")
            if event_id is None or not trigger_date:
                continue
            try:
                db.release_reminder(event_id, trigger_date, self._db_path)
            except Exception:
                log.exception(
                    "Không hoàn tác được trạng thái nhắc lịch %s ngày %s",
                    event_id,
                    trigger_date,
                )

    @staticmethod
    def _reminder_message(item: dict, trigger_type: str) -> str:
        if trigger_type == "pre":
            message = (
                f"Sắp đến giờ rồi! Bạn có lịch {item['title']} "
                f"lúc {item['start_time']}."
            )
        else:
            message = (
                f"Bạn có lịch {item['title']} đã bắt đầu lúc "
                f"{item['start_time']}."
            )
        if item.get("location"):
            message += f" Địa điểm: {item['location']}."
        return message

    def _payload_for_single(self, item: dict, trigger_type: str) -> dict:
        message = self._reminder_message(item, trigger_type)
        return {
            "event_id": item["event_id"],
            "trigger_date": item["trigger_date"],
            "reminder_type": trigger_type,
            "message": message,
            "title": item["title"],
            "start_time": item["start_time"],
            "location": item.get("location", ""),
            "kind": "reminder",
            "items": [
                {
                    "event_id": item["event_id"],
                    "trigger_date": item["trigger_date"],
                    "reminder_type": trigger_type,
                    "title": item["title"],
                    "start_time": item["start_time"],
                }
            ],
        }

    def _payload_for_summary(
        self,
        items: list[dict],
        target_day: date,
        today: date,
        trigger_date: str,
    ) -> dict:
        if target_day == today:
            prefix = "Hôm nay"
        elif target_day == today - timedelta(days=1):
            prefix = "Hôm qua"
        else:
            prefix = target_day.strftime("%d/%m")
        parts = []
        for item in items:
            part = f"{item['title']} lúc {item['start_time']}"
            if item.get("location"):
                part += f" ({item['location']})"
            parts.append(part)
        message = (
            f"{prefix} bạn đã bỏ lỡ {len(items)} lịch: "
            + ", ".join(parts)
            + "."
        )
        return {
            "event_id": None,
            "trigger_date": trigger_date,
            "reminder_type": "summary",
            "message": message,
            "title": f"Bạn có {len(items)} lịch đã lỡ",
            "start_time": "",
            "kind": "reminder_summary",
            "items": [
                {
                    "event_id": item["event_id"],
                    "trigger_date": item["trigger_date"],
                    "reminder_type": "summary",
                    "title": item["title"],
                    "start_time": item["start_time"],
                    "message": self._reminder_message(item, "catch_up"),
                }
                for item in items
            ],
        }

    def _claim_item(self, item: dict, reminder_type: str, now: datetime) -> bool:
        local_now = _coerce_local_naive(now)
        return db.claim_reminder(
            item["event_id"],
            item["trigger_date"],
            reminder_type,
            self._db_path,
            reminded_at=local_now.isoformat(timespec="seconds"),
        )

    def _deliver_payload(
        self,
        payload: dict,
        emit: Callable[[str], None] | None,
    ) -> bool:
        message = str(payload.get("message") or "")
        items = payload.get("items") or [payload]
        try:
            if emit is not None:
                emit(message)
                for item in items:
                    if item.get("event_id") is not None and item.get("trigger_date"):
                        self._sent.add(
                            (int(item["event_id"]), str(item["trigger_date"]))
                        )
            else:
                self.reminder_event.emit(payload)
                self.reminder.emit(message)
        except Exception:
            log.exception("Phát nhắc lịch thất bại; hoàn tác trạng thái đã nhắc")
            self._release_items(items)
            return False
        return True

    def check(
        self,
        now: datetime | None = None,
        emit: Callable[[str], None] | None = None,
    ) -> None:
        """Kiểm tra và phát nhắc. ``now``/``emit`` được inject khi test."""
        if self._stop.is_set():
            return
        now = _coerce_local_naive(now)
        today = now.date()
        if today != self._day:
            self._day = today
            keep_dates = {
                (today - timedelta(days=1)).isoformat(),
                today.isoformat(),
                (today + timedelta(days=1)).isoformat(),
            }
            self._sent = {k for k in self._sent if k[1] in keep_dates}

        candidate_days: list[tuple[date, datetime]] = [(today, now)]
        if now.hour == 0 or (now.hour * 60 + now.minute) <= self._catchup_minutes:
            y_dt = now - timedelta(days=1)
            candidate_days.append((y_dt.date(), y_dt))
        if now.hour >= 22:
            t_dt = now + timedelta(days=1)
            candidate_days.append((t_dt.date(), t_dt))

        for target_day, query_dt in candidate_days:
            trigger_date = target_day.isoformat()
            pre_items: list[dict] = []
            missed_items: list[dict] = []
            for event in today_events(query_dt, self._db_path):
                event_id = int(event["id"])
                if self._already_sent(event_id, trigger_date):
                    continue
                normalized = normalize_time_str(event.get("start_time"))
                if normalized is None:
                    continue
                hour, minute = int(normalized[:2]), int(normalized[3:5])
                start = datetime(
                    target_day.year,
                    target_day.month,
                    target_day.day,
                    hour,
                    minute,
                    0,
                )
                try:
                    remind = max(0, int(event.get("remind_min") or 0))
                except (TypeError, ValueError):
                    remind = 0
                item = {
                    "event_id": event_id,
                    "trigger_date": trigger_date,
                    "title": event["title"],
                    "start_time": event["start_time"],
                    "location": event.get("location") or "",
                    "start": start,
                    "remind": remind,
                    "within_catchup": False,
                }
                if start - timedelta(minutes=remind) <= now < start:
                    pre_items.append(item)
                elif start <= now:
                    within = now <= start + timedelta(
                        minutes=self._catchup_minutes
                    )
                    # Lịch hôm nay đã trôi qua (kể cả quá cửa sổ bù) vẫn được
                    # đưa vào danh sách tổng kết nếu có từ 2 lịch trở lên.
                    if within or target_day == today:
                        item["within_catchup"] = within
                        missed_items.append(item)

            if len(missed_items) >= self._summary_min_events:
                claimed = [
                    item
                    for item in missed_items
                    if self._claim_item(item, "summary", now)
                ]
                if len(claimed) >= self._summary_min_events:
                    payload = self._payload_for_summary(
                        claimed, target_day, today, trigger_date
                    )
                    self._deliver_payload(payload, emit)
                elif len(claimed) == 1 and claimed[0]["within_catchup"]:
                    payload = self._payload_for_single(claimed[0], "catch_up")
                    self._deliver_payload(payload, emit)
            elif len(missed_items) == 1 and missed_items[0]["within_catchup"]:
                item = missed_items[0]
                if self._claim_item(item, "catch_up", now):
                    payload = self._payload_for_single(item, "catch_up")
                    self._deliver_payload(payload, emit)

            for item in pre_items:
                if self._claim_item(item, "pre", now):
                    payload = self._payload_for_single(item, "pre")
                    self._deliver_payload(payload, emit)
