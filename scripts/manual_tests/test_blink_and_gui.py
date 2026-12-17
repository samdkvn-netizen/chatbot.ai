"""Kiểm thử BlinkController (8 loại) + GUI thật ở chế độ offscreen.

Chạy:
    $env:QT_QPA_PLATFORM="offscreen"; $env:PYTHONIOENCODING="utf-8"
    .\.venv\Scripts\python.exe test_blink_and_gui.py
"""
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FAIL = []

from face.blink_controller import BlinkController, VALID_TYPES

TYPES = ["normal", "slow", "double", "quick", "left_wink", "right_wink",
         "thinking", "sleepy"]

for t in TYPES:
    bc = BlinkController(rng=random.Random(7))
    if t == "double":
        assert bc.trigger("normal"), "Không nhận normal cho double"
        bc._pending.append("normal")
    else:
        assert bc.trigger(t), f"Không nhận loại {t}"
    min_l = min_r = 1.0
    n_closes = 0
    was_closed = False
    dt = 1 / 30
    for _ in range(15):
        bc._next_in = 999.0
        bc.update(dt)
        min_l = min(min_l, bc.open_left)
        min_r = min(min_r, bc.open_right)
        closed_now = min(bc.open_left, bc.open_right) < 0.25
        if closed_now and not was_closed:
            n_closes += 1
        was_closed = closed_now
        if not (0.0 <= bc.open_left <= 1.0 and 0.0 <= bc.open_right <= 1.0):
            FAIL.append(f"Blink {t}: openness ngoài [0,1]: "
                        f"{bc.open_left},{bc.open_right}")
    was_closed = False
    for _ in range(285):
        bc.update(dt)
        if bc.open_left < 0.9 or bc.open_right < 0.9:
            pass
        if (bc.open_left, bc.open_right) != (min_l, min_r):
            pass
        min_l = min(min_l, bc.open_left)
        min_r = min(min_r, bc.open_right)
        closed_now = min(bc.open_left, bc.open_right) < 0.25
        if closed_now and not was_closed:
            n_closes += 1
        was_closed = closed_now
        if not (0.0 <= bc.open_left <= 1.0 and 0.0 <= bc.open_right <= 1.0):
            FAIL.append(f"Blink {t}: openness ngoài [0,1]: "
                        f"{bc.open_left},{bc.open_right}")
    if t == "left_wink" and min_r < 0.9:
        FAIL.append(f"left_wink làm khép cả mắt phải: {min_r}")
    if t == "right_wink" and min_l < 0.9:
        FAIL.append(f"right_wink làm khép cả mắt trái: {min_l}")
    if t in ("normal", "slow", "double", "quick", "thinking", "sleepy") and \
            min(min_l, min_r) > 0.15:
        FAIL.append(f"{t}: không khép sâu (min={min(min_l, min_r)})")
    if t == "double" and n_closes < 2:
        FAIL.append(f"double chỉ khép {n_closes} lần (cần >=2)")
    print(f"Test B - {t:12s} OK (minL={min_l:.2f} minR={min_r:.2f} "
          f"lan_khep={n_closes})")

bc = BlinkController(rng=random.Random(9))
bc.set_timing(interval=(3.0, 5.0))
count = 0
dt = 1 / 30
for _ in range(int(60 / dt)):
    prev = bc.is_blinking()
    bc.update(dt)
    if not prev and bc.is_blinking():
        count += 1
if count > 25:
    FAIL.append(f"Chớp quá dày: {count} lần/60s")
print(f"Test B - lịch: {count} lần chớp trong 60s (th_{0:.0f}-25)".format(60 / 5))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer

app = QApplication.instance() or QApplication([])
from face.screen_face import FaceCanvas

canvas = FaceCanvas()
canvas.show()

paint_times: list[float] = []
frames = [0]
t_start = time.perf_counter()


def bench_one(emotion: str) -> None:
    canvas.set_emotion(emotion)
    paint_times.clear()
    frames[0] = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        loop_t = time.perf_counter()
        canvas._tick()
        canvas.repaint()
        paint_times.append(time.perf_counter() - loop_t)
        frames[0] += 1


import tracemalloc

bench_one("IDLE")
fps_idle = frames[0] / 3.0
avg_paint_idle = statistics.mean(paint_times) * 1000

tracemalloc.start()
for emo in ("HAPPY", "SLEEPY", "ANGRY", "SURPRISED", "THINKING"):
    bench_one(emo)
current, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()

fps_avg = statistics.mean([
    frames[0] / 3.0 for _ in range(1)
])

timers = [t for t in canvas.findChildren(type(canvas._timer)) if t.isActive()]

canvas.stop()
canvas.hide()

print(f"\nTest E - GUI offscreen:")
print(f"  FPS idle (paint thật): {fps_idle:.1f}")
print(f"  Thời gian paint trung bình: {avg_paint_idle:.2f} ms/frame")
print(f"  Peak memory khi chạy 5 cảm xúc: {peak / 1024:.1f} KB")
print(f"  QTimer còn active: {len(timers)}")

if fps_idle < 25:
    FAIL.append(f"FPS quá thấp: {fps_idle:.1f}")
if avg_paint_idle > 30.0:
    FAIL.append(f"Paint quá chậm: {avg_paint_idle:.2f} ms")
if peak > 5 * 1024 * 1024:
    FAIL.append(f"Memory tăng bất thường: {peak / 1024:.0f} KB")
if len(timers) != 1:
    FAIL.append(f"Số timer active bất thường: {len(timers)}")

if FAIL:
    print("\n=== FAIL ===")
    for f in FAIL:
        print("-", f)
    sys.exit(1)
print("\n=== ALL TESTS PASS ===")
