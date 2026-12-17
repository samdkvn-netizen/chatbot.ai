#!/usr/bin/env python3
"""Test gửi liên tiếp nhiều câu và gửi đè khi đang phản hồi."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication

import berry_app
from berry_app import (
    BerryWindow,
    PROCESSING_IDLE,
    PROCESSING_THINKING,
    PROCESSING_RESPONDING,
)
from face.screen_face import DEFAULT

tmp = Path(tempfile.gettempdir()) / "_berry_seq_history.json"
berry_app.config.HISTORY_PATH = tmp

app = QApplication.instance() or QApplication([sys.argv[0]])
win = BerryWindow({"voice_enabled": False, "idle_actions": False, "auto_listen": False}, [])
win._voice_enabled = False
win._no_persist = True

results = []


def check(name, cond, extra=""):
    results.append(bool(cond))
    print(("[PASS] " if cond else "[FAIL] ") + name + ((" :: " + extra) if extra else ""))


def finish_turn():
    """Giả lập kết thúc hiển thị (hết hold) rồi reset."""
    win._emotion_hold_until = 0.0
    win._speaking = False
    win._face.set_speaking(False)
    win._reset_expression(win._expr_seq)


turns = [
    ("vui", "Chúc mừng nhé!", "vui"),
    ("buon", "Mình tiếc cho bạn.", "buon"),
    ("quan_tam", "Bạn nghỉ ngơi nhé.", "quan_tam"),
    ("ngac_nhien", "Ồ thật bất ngờ!", "ngac_nhien"),
    ("tinh_nghich", "Hihi trêu tí thôi!", "tinh_nghich"),
]

for i, (emo, reply, expr) in enumerate(turns, 1):
    win._set_processing_state(PROCESSING_THINKING)
    step_thinking = win._processing_state == PROCESSING_THINKING
    win._on_reply(emo, reply)
    step_responding = win._processing_state == PROCESSING_RESPONDING
    step_expr = win._face.expression() == expr
    finish_turn()
    step_idle = win._processing_state == PROCESSING_IDLE
    step_default = win._face.expression() == DEFAULT
    ok = step_thinking and step_responding and step_expr and step_idle and step_default
    check(f"turn {i} ({emo}) full cycle",
          ok,
          f"think={step_thinking} resp={step_responding} expr={step_expr} "
          f"idle={step_idle} default={step_default}")

win._on_reply("vui", "Câu trả lời đầu tiên.")
check("overlap: in RESPONDING", win._processing_state == PROCESSING_RESPONDING)
win._set_processing_state(PROCESSING_THINKING)
check("overlap: new submit -> THINKING + busy", win._processing_state == PROCESSING_THINKING and win._busy)
win._reset_expression(win._expr_seq)
check("overlap: stale reset blocked during THINKING",
      win._processing_state == PROCESSING_THINKING)
win._on_reply("quan_tam", "Mình nghe đây, bạn kể đi.")
check("overlap: new reply applied", win._face.expression() == "quan_tam")
finish_turn()
check("overlap: ends IDLE", win._processing_state == PROCESSING_IDLE)

win._set_processing_state(PROCESSING_THINKING)
win._on_chat_failed("timeout giả lập")
check("error during THINKING -> not stuck", win._processing_state == PROCESSING_RESPONDING)
check("error shows lo_lang", win._face.expression() == "lo_lang")
finish_turn()
check("error cleanup -> IDLE", win._processing_state == PROCESSING_IDLE)

try:
    win._scheduler.stop()
except Exception:
    pass
win.close()
if tmp.exists():
    try:
        tmp.unlink()
    except Exception:
        pass

passed = sum(results)
print(f"\nRESULT: {passed}/{len(results)} checks passed")
if passed != len(results):
    print("SOME CHECKS FAILED")
    sys.exit(1)
print("ALL SEQUENTIAL CHECKS PASSED")
