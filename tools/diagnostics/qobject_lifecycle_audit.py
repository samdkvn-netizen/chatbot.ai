"""Phase 10A Diagnostic: QObject Lifecycle & Ownership Audit (Read-Only).

Đo số lượng và phân loại QObject theo class, C++ validity (shiboken6.isValid),
parent ownership và Python referrers qua các chu kỳ 1 / 5 / 10 / 20 mở-đóng
BerryWindow trên Windows QPA thật.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import tempfile
from collections import Counter
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_tmp_dir = Path(tempfile.mkdtemp(prefix="berry_p10a_"))
os.environ["BERRY_DATA_DIR"] = str(_tmp_dir)
os.environ.pop("QT_QPA_PLATFORM", None)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_psapi = ctypes.WinDLL("psapi")
_kernel32 = ctypes.WinDLL("kernel32")
_user32 = ctypes.WinDLL("user32")
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
_user32.GetGuiResources.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_user32.GetGuiResources.restype = wintypes.DWORD


def _sys_stats() -> dict:
    h = _kernel32.GetCurrentProcess()
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
    return {
        "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 2),
        "gdi": int(_user32.GetGuiResources(h, 0)),
        "user": int(_user32.GetGuiResources(h, 1)),
    }


import shiboken6  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QThread, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import berry_app  # noqa: E402

berry_app.prewarm_async = lambda *a, **k: None


def _snapshot_qobjects(app: QApplication) -> dict:
    """Thu thập thống kê QObject mà KHÔNG giữ tham chiếu sau khi trả về."""
    by_class: Counter[str] = Counter()
    valid_by_class: Counter[str] = Counter()
    invalid_by_class: Counter[str] = Counter()
    parentless_by_class: Counter[str] = Counter()
    parent_map: Counter[str] = Counter()
    widgets_valid = 0
    threads_valid = 0
    threads_running = 0
    timers_valid = 0
    timers_active = 0

    for obj in gc.get_objects():
        if not isinstance(obj, QObject):
            continue
        py_cls = type(obj).__name__
        if shiboken6.isValid(obj):
            try:
                qt_cls = obj.metaObject().className()
            except Exception:
                qt_cls = py_cls
            key = f"{py_cls} ({qt_cls})" if py_cls != qt_cls else py_cls
            by_class[key] += 1
            valid_by_class[key] += 1
            try:
                parent = obj.parent()
            except Exception:
                parent = None
            if parent is None:
                parentless_by_class[key] += 1
                parent_map[f"{key} <- None"] += 1
            else:
                p_cls = type(parent).__name__
                parent_map[f"{key} <- {p_cls}"] += 1
            if isinstance(obj, QWidget):
                widgets_valid += 1
            if isinstance(obj, QThread):
                threads_valid += 1
                try:
                    if obj.isRunning():
                        threads_running += 1
                except Exception:
                    pass
            if isinstance(obj, QTimer):
                timers_valid += 1
                try:
                    if obj.isActive():
                        timers_active += 1
                except Exception:
                    pass
        else:
            key = f"{py_cls} [C++ DELETED]"
            by_class[key] += 1
            invalid_by_class[py_cls] += 1

    top_widgets = [
        f"{type(w).__name__}(visible={w.isVisible()})"
        for w in app.topLevelWidgets()
    ]
    return {
        "sys": _sys_stats(),
        "total_qobjects": sum(by_class.values()),
        "valid_qobjects": sum(valid_by_class.values()),
        "invalid_wrappers": sum(invalid_by_class.values()),
        "widgets_valid": widgets_valid,
        "threads_valid": threads_valid,
        "threads_running": threads_running,
        "timers_valid": timers_valid,
        "timers_active": timers_active,
        "top_level_widgets": top_widgets,
        "by_class": dict(by_class.most_common()),
        "valid_by_class": dict(valid_by_class.most_common()),
        "invalid_by_class": dict(invalid_by_class.most_common()),
        "parentless_by_class": dict(parentless_by_class.most_common()),
        "parent_map": dict(parent_map.most_common(40)),
    }


def _inspect_survivor_referrers(target_cls_names: tuple[str, ...]) -> list[dict]:
    """Lấy danh sách referrer thực tế của các đối tượng còn sống ngoài dự kiến."""
    findings = []
    for obj in gc.get_objects():
        if not isinstance(obj, QObject):
            continue
        name = type(obj).__name__
        if name not in target_cls_names:
            continue
        valid = shiboken6.isValid(obj)
        refs_summary = []
        for r in gc.get_referrers(obj):
            if r is findings:
                continue
            r_type = type(r).__name__
            detail = ""
            if isinstance(r, dict):
                keys = [str(k) for k, v in r.items() if v is obj][:5]
                owner = r.get("__name__") or r.get("__qualname__") or ""
                detail = f"keys={keys} owner={owner}"
            elif isinstance(r, (list, tuple, set)):
                detail = f"len={len(r)}"
            else:
                detail = repr(r)[:90]
            refs_summary.append(f"{r_type}({detail})")
        findings.append(
            {
                "class": name,
                "cpp_valid": valid,
                "parent": type(obj.parent()).__name__ if valid and obj.parent() else None,
                "referrers": refs_summary[:10],
            }
        )
        if len(findings) >= 8:
            break
    return findings


def _run_one_cycle(app: QApplication, capture_stages: bool = False) -> dict | None:
    stages: dict[str, dict] = {}
    win = berry_app.BerryWindow({"voice_enabled": False, "auto_listen": False}, [])
    win._no_persist = True
    win.show()
    QTimer.singleShot(120, app.quit)
    app.exec()
    if capture_stages:
        stages["2_after_init"] = _snapshot_qobjects(app)

    win.close()
    if capture_stages:
        stages["3_after_close"] = _snapshot_qobjects(app)

    win.deleteLater()
    win = None
    QCoreApplication.sendPostedEvents(None, int(QEvent.Type.DeferredDelete))
    app.processEvents()
    if capture_stages:
        stages["4_after_deferred_delete"] = _snapshot_qobjects(app)

    gc.collect()
    QCoreApplication.sendPostedEvents(None, int(QEvent.Type.DeferredDelete))
    app.processEvents()
    gc.collect()
    if capture_stages:
        stages["5_after_gc"] = _snapshot_qobjects(app)
        return stages
    return None


def main() -> int:
    app = QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    gc.collect()

    report: dict = {
        "qpa_backend": app.platformName(),
        "before_open": _snapshot_qobjects(app),
        "cycle1_stages": {},
        "checkpoints": {},
        "survivors_after_20": [],
    }

    checkpoints = {1, 5, 10, 20}
    for i in range(1, 21):
        stages = _run_one_cycle(app, capture_stages=(i == 1))
        if i == 1 and stages is not None:
            report["cycle1_stages"] = stages
        if i in checkpoints:
            report["checkpoints"][str(i)] = _snapshot_qobjects(app)

    report["survivors_after_20"] = _inspect_survivor_referrers(
        ("BerryWindow", "ChatWindow", "HoverToolbar", "FaceCanvas", "ReminderWorker")
    )

    out_path = _tmp_dir / "phase10a_audit.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"AUDIT_JSON={out_path}")
    print(f"QPA={report['qpa_backend']}")
    b = report["before_open"]
    print(
        f"BEFORE_OPEN: total={b['total_qobjects']} valid={b['valid_qobjects']} "
        f"invalid={b['invalid_wrappers']} topW={len(b['top_level_widgets'])} rss={b['sys']['rss_mb']}MB"
    )
    for k, s in report["cycle1_stages"].items():
        print(
            f"  STAGE {k}: total={s['total_qobjects']} valid={s['valid_qobjects']} "
            f"invalid={s['invalid_wrappers']} widgets={s['widgets_valid']} "
            f"threads={s['threads_valid']}(run={s['threads_running']}) "
            f"timers={s['timers_valid']}(act={s['timers_active']}) "
            f"topW={len(s['top_level_widgets'])} rss={s['sys']['rss_mb']}MB"
        )
    for c in ("1", "5", "10", "20"):
        s = report["checkpoints"][c]
        print(
            f"CHECKPOINT {int(c):2d}: total={s['total_qobjects']:3d} valid={s['valid_qobjects']:3d} "
            f"invalid={s['invalid_wrappers']:3d} widgets={s['widgets_valid']:2d} "
            f"threads={s['threads_valid']}(run={s['threads_running']}) "
            f"timers={s['timers_valid']}(act={s['timers_active']}) "
            f"topW={len(s['top_level_widgets'])} rss={s['sys']['rss_mb']}MB "
            f"gdi={s['sys']['gdi']} user={s['sys']['user']}"
        )
    print("SURVIVORS_AFTER_20:", len(report["survivors_after_20"]))
    for sv in report["survivors_after_20"][:5]:
        print(" ", sv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
