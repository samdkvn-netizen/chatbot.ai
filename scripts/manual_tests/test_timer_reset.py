#!/usr/bin/env python3
"""Test thật: sau phản hồi, timer tự đưa trạng thái về IDLE, UI không treo."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import berry_app
from berry_app import (
    BerryWindow,
    PROCESSING_IDLE,
    PROCESSING_RESPONDING,
)
from face.screen_face import DEFAULT

tmp = Path(tempfile.gettempdir()) / "_berry_timer_history.json"
berry_app.config.HISTORY_PATH = tmp

app = QApplication.instance() or QApplication([sys.argv[0]])
win = BerryWindow({"voice_enabled": False, "idle_actions": False, "auto_listen": False}, [])
win._voice_enabled = False
win._no_persist = True

ticks = {"n": 0}
state = {"done": False}


def tick():
    ticks["n"] += 1


ticker = QTimer()
ticker.timeout.connect(tick)
ticker.start(100)

win._on_reply("vui", "Chúc mừng bạn nhé, một ngày tuyệt vời!")


def check():
    elapsed = time.perf_counter() - start
    print(f"Elapsed ~{elapsed:.1f}s, event-loop ticks={ticks['n']}")
    print(f"processing_state={win._processing_state}")
    print(f"expression={win._face.expression()}")
    ok_state = win._processing_state == PROCESSING_IDLE
    ok_expr = win._face.expression() == DEFAULT
    ok_alive = ticks["n"] > 50
    print(f"[{'PASS' if ok_state else 'FAIL'}] auto -> IDLE")
    print(f"[{'PASS' if ok_expr else 'FAIL'}] auto -> default expression")
    print(f"[{'PASS' if ok_alive else 'FAIL'}] event loop alive (ticks>50)")

    win._set_processing_state(berry_app.PROCESSING_THINKING)
    win._face.set_expression("vui")
    ok_ui = win._face.expression() == "vui"
    print(f"[{'PASS' if ok_ui else 'FAIL'}] expression update while THINKING")
    win._set_processing_state(PROCESSING_IDLE)
    win._set_emotion("binh_thuong")

    global_all_ok = ok_state and ok_expr and ok_alive and ok_ui
    print("RESULT:", "ALL PASS" if global_all_ok else "SOME FAILED")
    state["done"] = True
    state["ok"] = global_all_ok

    try:
        win._scheduler.stop()
    except Exception:
        pass
    try:
        win.close()
    except Exception:
        pass
    if tmp.exists():
        try:
            tmp.unlink()
        except Exception:
            pass
    app.quit()


start = time.perf_counter()
QTimer.singleShot(9500, check)
rc = app.exec()
sys.exit(0 if state.get("ok") else 1)
