"""Khởi tạo ứng dụng, logging, cấu hình JSON, khóa single-instance và worker nền."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QWidget

from core import config, dialogue, history_cleanup

LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def configure_logging(
    log_path: Path | str | None = None,
    *,
    max_bytes: int = LOG_MAX_BYTES,
    backup_count: int = LOG_BACKUP_COUNT,
    level: int = logging.INFO,
) -> logging.Handler:
    """Cấu hình RotatingFileHandler an toàn, không nhân đôi handler khi gọi lại.

    Nếu không thể mở file log (ví dụ lỗi quyền NTFS hoặc file đang bị khóa),
    chuyển sang ``StreamHandler`` dự phòng để không làm sập ứng dụng lúc khởi động.
    """
    target = Path(log_path or config.LOG_PATH).resolve()
    target_key = str(target).casefold()

    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(LOG_FORMAT)

    for existing in root.handlers:
        base = getattr(existing, "baseFilename", None)
        if isinstance(existing, RotatingFileHandler) and base:
            if str(Path(base).resolve()).casefold() == target_key:
                existing.setLevel(level)
                existing.setFormatter(formatter)
                return existing

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = RotatingFileHandler(
            str(target),
            maxBytes=max(1024, int(max_bytes)),
            backupCount=max(1, int(backup_count)),
            encoding="utf-8",
        )
    except OSError:
        handler = logging.StreamHandler()
    handler.setLevel(level)
    handler.setFormatter(formatter)
    root.addHandler(handler)
    return handler


log = logging.getLogger(__name__)

EMOTION_MAP = {
    "binh_thuong": "binh_thuong",
    "vui": "vui",
    "hao_hung": "hao_hung",
    "buon": "buon",
    "ngac_nhien": "ngac_nhien",
    "lo_lang": "lo_lang",
    "dang_nghi": "dang_nghi",
    "buon_ngu": "buon_ngu",
    "quan_tam": "quan_tam",
    "tinh_nghich": "tinh_nghich",
    "to_mo": "to_mo",
    "lang_nghe": "lang_nghe",
    "ngai_ngung": "ngai",
    "lam_nung": "tim",
    "nho_nho": "quan_tam",
    "vui_mung": "hao_hung",
    "tim": "tim",
    "yeu_thuong": "tim",
    "gian": "gian",
    "xoay": "xoay",
    "boi_roi": "xoay",
    "tu_tin": "tu_tin",
    "tu_hao": "tu_tin",
    "cuoi_tinh_nghich": "cuoi_tinh_nghich",
    "doi_may": "doi_may",
    "dac_y": "dac_y",
    "hoai_nghi": "hoai_nghi",
    "kien_quyet": "kien_quyet",
    "gian_doi": "gian_doi",
    "dong_cam": "dong_cam",
    "nhac_nho": "nhac_nho",
}

EMOTION_TO_STATE = {
    "binh_thuong": "NEUTRAL",
    "vui": "HAPPY",
    "hao_hung": "EXCITED",
    "buon": "SAD",
    "ngac_nhien": "SURPRISED",
    "lo_lang": "CARING",
    "dang_nghi": "THINKING",
    "buon_ngu": "SLEEPY",
    "quan_tam": "CARING",
    "tinh_nghich": "HAPPY",
    "dong_cam": "CARING",
    "nhac_nho": "NEUTRAL",
    "to_mo": "CURIOUS",
    "ngai_ngung": "NEUTRAL",
    "lam_nung": "HAPPY",
    "nho_nho": "CARING",
    "vui_mung": "EXCITED",
    "met_moi": "SLEEPY",
}

PROCESSING_IDLE = "IDLE"
PROCESSING_THINKING = "THINKING"
PROCESSING_RESPONDING = "RESPONDING"
THINKING_EXPRESSION = "dang_nghi"


def load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            log.exception("load %s failed, using default", path)
    return default


def save_json(path: Path, obj) -> None:
    """Ghi JSON an toàn theo kiểu atomic (file tạm cùng thư mục + os.replace).

    Với ``chat_history.json``, lấy cùng khóa với
    ``history_cleanup._purge_json_history`` để dọn dẹp và ghi định kỳ không
    bao giờ chạy chồng lên nhau.
    """
    tmp_path: Path | None = None
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(obj, ensure_ascii=False, indent=2)
        with history_cleanup.json_history_lock(path):
            tmp_path = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
            tmp_path = None
    except Exception:
        log.exception("save %s failed", path)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                log.debug("Không xóa được file tạm %s", tmp_path, exc_info=True)


class _HistorySaveWorker(QThread):
    """Luồng nền duy nhất tuần tự hóa việc ghi ``chat_history.json``.

    - Không chặn GUI thread khi tuần tự hóa và ghi file JSON.
    - Gộp (coalesce) nhiều yêu cầu ghi liên tiếp thành bản chụp mới nhất theo
      số thứ tự đơn điệu ``_seq`` -> không chạy song song và không bao giờ ghi
      dữ liệu cũ đè lên dữ liệu mới.
    - ``flush_and_stop()`` xả sạch bản chụp cuối trước khi đóng ứng dụng.
    """

    def __init__(self, owner: QWidget | None = None) -> None:
        super().__init__(owner)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._done_cond = threading.Condition(self._lock)
        self._seq = 0
        self._written_seq = 0
        self._writing = False
        self._stop_requested = False
        self._pending: tuple[int, Path, list, Callable[[Path, object], None]] | None = None

    def schedule(
        self,
        path: Path | str,
        history: list,
        writer: Callable[[Path, object], None] = save_json,
    ) -> int:
        """Lên lịch ghi bản chụp bất biến của ``history`` ở luồng nền."""
        snapshot = [dict(item) if isinstance(item, dict) else item for item in (history or [])]
        target = Path(path)
        need_start = False
        with self._lock:
            if self._stop_requested:
                return self._seq
            self._seq += 1
            seq = self._seq
            self._pending = (seq, target, snapshot, writer)
            need_start = not self.isRunning()
            self._cond.notify()
        if need_start:
            self.start()
        return seq

    def run(self) -> None:  # pragma: no cover - chạy trên QThread nền
        while True:
            with self._lock:
                while self._pending is None and not self._stop_requested:
                    self._cond.wait()
                if self._pending is None:
                    break
                seq, target, snapshot, writer = self._pending
                self._pending = None
                self._writing = True

            try:
                if seq > self._written_seq:
                    writer(target, snapshot)
            except Exception:
                log.exception("Ghi lịch sử chat nền thất bại: %s", target)
            finally:
                with self._lock:
                    if seq > self._written_seq:
                        self._written_seq = seq
                    self._writing = False
                    self._done_cond.notify_all()

    def flush(self, timeout_ms: int = 3000) -> bool:
        """Chờ bản chụp đang chờ/đang ghi hoàn tất (không dừng worker)."""
        deadline = max(0.05, timeout_ms / 1000.0)
        with self._lock:
            if self._pending is None and not self._writing:
                return True
            self._done_cond.wait_for(
                lambda: self._pending is None and not self._writing,
                timeout=deadline,
            )
            return self._pending is None and not self._writing

    def flush_and_stop(self, timeout_ms: int = 3000) -> None:
        """Đảm bảo bản chụp mới nhất được ghi xuống đĩa và dừng worker sạch sẽ."""
        with self._lock:
            self._stop_requested = True
            self._cond.notify_all()
        if self.isRunning():
            self.wait(max(200, int(timeout_ms)))
        leftover = None
        with self._lock:
            if self._pending is not None:
                leftover = self._pending
                self._pending = None
        if leftover is not None:
            seq, target, snapshot, writer = leftover
            if seq > self._written_seq:
                try:
                    writer(target, snapshot)
                except Exception:
                    log.exception("Ghi đồng bộ lịch sử khi thoát thất bại: %s", target)


_lock_sock = None
_lock_stop = threading.Event()


def _notify_existing_instance(port: int) -> None:
    """Gửi tín hiệu đánh thức cửa sổ Berry đang chạy ở tiến trình khác."""
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.3) as conn:
            conn.sendall(b"SHOW\n")
    except OSError:
        pass


def acquire_single_instance() -> bool:
    global _lock_sock
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", config.LOCK_PORT))
        sock.listen(4)
        _lock_stop.clear()
        _lock_sock = sock
        return True
    except OSError:
        sock.close()
        _notify_existing_instance(config.LOCK_PORT)
        return False


def start_instance_wakeup_listener(on_wakeup: Callable[[], None]) -> None:
    """Lắng nghe tín hiệu từ instance thứ 2 để đưa cửa sổ Berry lên trước."""
    sock = _lock_sock
    if sock is None or not callable(on_wakeup):
        return
    sock.settimeout(0.5)

    def _listen() -> None:
        while not _lock_stop.is_set() and _lock_sock is sock:
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                with conn:
                    conn.settimeout(0.3)
                    data = conn.recv(32)
                if not data or b"SHOW" in data.upper():
                    on_wakeup()
            except Exception:
                log.debug("Xử lý tín hiệu đánh thức single-instance lỗi", exc_info=True)

    threading.Thread(target=_listen, name="berry-instance-wakeup", daemon=True).start()


def release_single_instance() -> None:
    """Giải phóng cổng khóa single-instance khi thoát ứng dụng."""
    global _lock_sock
    _lock_stop.set()
    sock = _lock_sock
    _lock_sock = None
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass


def stop_thread(thread, timeout_ms: int = 3000) -> None:
    """Dừng QThread an toàn khi thoát, kể cả khi luồng đang chờ mạng."""
    if thread is None:
        return
    try:
        if not thread.isRunning():
            return
        thread.quit()
        if thread.wait(timeout_ms):
            return
        thread.wait(2000)
        log.warning("Thread %s did not stop within timeout", thread)
    except Exception:
        log.debug("Không dừng được thread %s", thread, exc_info=True)


class _ProactiveDialogueWorker(QThread):
    """Gọi dialogue.generate_reply trong luồng nền, không chặn GUI."""

    result_ready = Signal(object)

    def __init__(self, owner: QWidget, snapshot, recent_texts: list[str]) -> None:
        super().__init__(owner)
        self._snapshot = snapshot
        self._recent_texts = list(recent_texts)

    def run(self) -> None:  # pragma: no cover - chạy trên thread riêng
        reply = None
        try:
            reply = dialogue.generate_reply(
                self._snapshot,
                recent_texts=self._recent_texts,
                num_predict=config.PROACTIVE_LLM_NUM_PREDICT,
            )
        except Exception:
            log.debug("ProactiveDialogueWorker lỗi", exc_info=True)
        self.result_ready.emit(reply)


class _HistoryCleanupWorker(QThread):
    """Dọn lịch sử trò chuyện quá hạn ở luồng nền, không chặn GUI."""

    result_ready = Signal(dict)

    def __init__(
        self,
        owner: QWidget | None = None,
        *,
        flush_fn: Callable[[], object] | None = None,
        purge_json: bool = True,
    ) -> None:
        super().__init__(owner)
        self._flush_fn = flush_fn
        self._purge_json = bool(purge_json)

    def run(self) -> None:  # pragma: no cover - chạy trên thread riêng
        result = {"skipped": True, "reason": "exception"}
        try:
            if callable(self._flush_fn):
                try:
                    self._flush_fn()
                except Exception:
                    log.debug("Flush lịch sử trước khi dọn lỗi", exc_info=True)
            if self._purge_json:
                result = history_cleanup.purge_expired_history()
            else:
                result = history_cleanup.purge_expired_history(purge_json=False)
        except Exception:
            log.debug("HistoryCleanupWorker lỗi", exc_info=True)
        self.result_ready.emit(result)
