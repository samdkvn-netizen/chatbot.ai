"""Kiểm thử headless hệ thống mắt Berry (không cần cửa sổ)."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from face.gaze_controller import GazeController, GAZE_MAX_X, GAZE_MAX_Y

FAIL = []

gc = GazeController(rng=random.Random(1))
names = ["center", "left", "right", "up", "down",
         "up_left", "up_right", "down_left", "down_right"]
for n in names:
    gc.look_direction(n, hold=0.2)
    for _ in range(60):
        gc.update(1 / 30)
    g = gc.gaze
    if abs(g[0]) > GAZE_MAX_X + 0.01 or abs(g[1]) > GAZE_MAX_Y + 0.01:
        FAIL.append(f"Test A: gaze {n} vượt giới hạn: {g}")
print("Test A - 9 hướng nhìn, giá trị gaze:", [
    (n, gc.gaze if gc.look_direction(n) is None else None) for n in ()] or "OK clamp")

gc2 = GazeController(rng=random.Random(2))
results = {}
for n in names:
    gc2.look_direction(n, hold=0.2)
    for _ in range(90):
        gc2.update(1 / 30)
    results[n] = tuple(round(v, 2) for v in gc2.gaze)
print("Test A - gaze mỗi hướng:", results)
if abs(results["left"][0] - results["right"][0]) < 2:
    FAIL.append("Test A: trái/phải không phân biệt rõ")

from face.gaze_controller import EMOTION_PRESETS
for emo in EMOTION_PRESETS:
    gc2.set_emotion(emo)
    for _ in range(120):
        gc2.update(1 / 30)
    p = gc2.emotion_params
    if not (0.3 <= p.eye_openness <= 1.3):
        FAIL.append(f"Test C: {emo} openness lỗi: {p.eye_openness}")
print("Test C - duyệt", len(EMOTION_PRESETS), "cảm xúc OK")

gc2.set_emotion("HAPPY")
for _ in range(200): gc2.update(1 / 30)
h_open = gc2.emotion_params.eye_openness
gc2.set_emotion("SLEEPY")
for _ in range(200): gc2.update(1 / 30)
s_open = gc2.emotion_params.eye_openness
if not (s_open < h_open - 0.2):
    FAIL.append(f"Test C: SLEEPY ({s_open:.2f}) không thấp hơn HAPPY ({h_open:.2f}) rõ rệt")
print(f"Test C - HAPPY openness={h_open:.2f}, SLEEPY={s_open:.2f} (phải giảm) OK")

gc2.set_emotion("IDLE")
prev = gc2.gaze
max_jump = 0.0
gc2.look_direction("right", hold=0.2)
for _ in range(300):
    gc2.update(1 / 30)
    cur = gc2.gaze
    max_jump = max(max_jump, math.hypot(cur[0] - prev[0], cur[1] - prev[1]))
    prev = cur
print(f"Test chuyển tiếp: max step = {max_jump:.3f} px/frame (cần < 0.6)")
if max_jump > 0.6:
    FAIL.append(f"Chuyển gaze quá nhanh: {max_jump}")

gc3 = GazeController(rng=random.Random(3))
directions_seen = set()
for _ in range(int(300 / (1 / 30))):
    gc3.update(1 / 30)
    directions_seen.add((round(gc3.gaze[0]), round(gc3.gaze[1])))
print(f"Test D - ambient 300s: {len(directions_seen)} vị trí gaze khác nhau (cần > 8)")
if len(directions_seen) <= 8:
    FAIL.append("Ambient gaze quá ít biến thiên")

from face import screen_face as sf
for emo_name in ("IDLE", "HAPPY", "SLEEPY", "ANGRY", "SURPRISED"):
    p = sf.get_gaze_controller()
    p.set_emotion(emo_name)
    for _ in range(200):
        p.update(1 / 30)
    ep = p.emotion_params
    params = {
        "gaze": p.gaze,
        "pupil_scale": ep.pupil_scale,
        "eyelid_top": ep.eyelid_top,
        "eyelid_bottom": ep.eyelid_bottom,
        "eyelid_tilt": ep.eyelid_tilt,
        "eye_openness": ep.eye_openness,
        "asymmetry_offset": 0.08,
    }
    shapes = sf.build("binh_thuong", t=1.0, k=1.0, eye_params=params)
    if not shapes:
        FAIL.append(f"build với {emo_name} trả về rỗng")
print("Test build với eye_params cho 5 cảm xúc OK")

for name in sf.ORDER:
    shapes = sf.build(name, t=0.5, k=1.0)
    if not shapes:
        FAIL.append(f"build({name}) rỗng")
print("Regression: 21 biểu cảm cũ vẽ OK")

if FAIL:
    print("\n=== FAIL ===")
    for f in FAIL:
        print("-", f)
    sys.exit(1)
print("\n=== ALL TESTS PASS ===")
