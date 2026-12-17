#!/usr/bin/env python3
"""Test máy trạng thái xử lý + cảm xúc của BerryWindow (chạy Qt offscreen)."""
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
    EMOTION_MAP,
)
from face.screen_face import DEFAULT

tmp = Path(tempfile.gettempdir()) / "_berry_test_history.json"
berry_app.config.HISTORY_PATH = tmp

app = QApplication.instance() or QApplication([sys.argv[0]])

cfg = {"voice_enabled": False, "idle_actions": False, "auto_listen": False}
win = BerryWindow(cfg, [])
win._voice_enabled = False
win._auto_listen = False
win._idle_enabled = False
win._no_persist = True

results = []


def check(name, cond, extra=""):
    results.append((name, bool(cond), extra))
    print(("[PASS] " if cond else "[FAIL] ") + name + ((" :: " + extra) if extra else ""))


try:
    win._set_processing_state(PROCESSING_THINKING)
    check("submit -> THINKING", win._processing_state == PROCESSING_THINKING)
    check("THINKING expression = dang_nghi", win._face.expression() == "dang_nghi",
          win._face.expression())
    check("THINKING busy=True", win._busy is True)

    win._last_user_text = "Mình vui quá"
    win._on_reply("vui", "Chúc mừng bạn nhé! Hôm nay tuyệt vời rồi.")
    check("reply vui -> RESPONDING", win._processing_state == PROCESSING_RESPONDING)
    check("reply vui -> expression vui", win._face.expression() == "vui",
          win._face.expression())
    check("RESPONDING busy=False", win._busy is False)

    win._emotion_hold_until = 0.0
    win._speaking = False
    win._face.set_speaking(False)
    win._expr_seq += 0
    win._reset_expression(win._expr_seq)
    check("finish -> IDLE", win._processing_state == PROCESSING_IDLE)
    check("finish -> expression default", win._face.expression() == DEFAULT,
          win._face.expression())

    win._on_reply("buon", "Mình hiểu cảm giác đó, bạn đừng buồn nhé.")
    check("reply buon -> expression buon", win._face.expression() == "buon",
          win._face.expression())

    win._on_reply("binh_thuong", "Mình chưa có thông tin đó.")
    check("reply neutral -> binh_thuong", win._face.expression() == "binh_thuong",
          win._face.expression())

    win._on_reply("emotion_bay_ba", "Nội dung nào đó.")
    check("invalid label -> default expression", win._face.expression() == DEFAULT,
          win._face.expression())

    win._on_reply("quan_tam", "Bạn nghỉ ngơi nhé.")
    check("quan_tam -> expression quan_tam", win._face.expression() == "quan_tam",
          win._face.expression())
    win._on_reply("tinh_nghich", "Haha bạn bị lừa rồi!")
    check("tinh_nghich -> expression tinh_nghich", win._face.expression() == "tinh_nghich",
          win._face.expression())

    win._set_processing_state(PROCESSING_THINKING)
    win._on_chat_failed("boom")
    check("error -> lo_lang", win._face.expression() == "lo_lang",
          win._face.expression())
    win._emotion_hold_until = 0.0
    win._speaking = False
    win._face.set_speaking(False)
    win._reset_expression(win._expr_seq)
    check("error cleanup -> IDLE", win._processing_state == PROCESSING_IDLE)
    check("error cleanup -> default", win._face.expression() == DEFAULT,
          win._face.expression())

    win._set_processing_state(PROCESSING_THINKING)
    win._speaking = False
    win._reset_expression(win._expr_seq)
    check("reset blocked during THINKING", win._processing_state == PROCESSING_THINKING)

    win._set_emotion("vui")
    first_ts = win._emotion_changed_at
    win._set_emotion("vui")
    check("debounce same emotion keeps timestamp", win._emotion_changed_at == first_ts)

    win._set_processing_state(PROCESSING_IDLE)
    win._set_emotion("binh_thuong")
    check("final IDLE + default", win._processing_state == PROCESSING_IDLE
          and win._face.expression() == DEFAULT)

finally:
    try:
        win._scheduler.stop()
    except Exception:
        pass
    try:
        win.close()
    except Exception:
        pass
    try:
        if tmp.exists():
            tmp.unlink()
    except Exception:
        pass

passed = sum(1 for _, ok, _ in results if ok)
total = len(results)
print()
print(f"RESULT: {passed}/{total} checks passed")
if passed != total:
    print("SOME CHECKS FAILED")
    sys.exit(1)
print("ALL STATE-MACHINE CHECKS PASSED")
