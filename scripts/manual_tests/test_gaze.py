#!/usr/bin/env python3
"""Test gaze: chuyển gaze về mục tiêu và ambient.

Cập nhật 2026-12-06 (verification): API cũ (GazeTarget, ctrl._target,
ctrl.reset_to_idle) đã được refactor khỏi GazeController từ trước (không phải
regression của đợt biểu cảm). Controller hiện dùng _goal/_current + look_at(),
look_direction() và ambient tự động. Test giữ nguyên MỤC TIÊU ban đầu:
  1) gaze di chuyển về phía mục tiêu,
  2) ambient gaze hoạt động khi không focused.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from face.gaze_controller import GazeController, GAZE_LEFT, GAZE_CENTER

left = [0]
ok = True

print('=== Test chuyen gaze ===')
ctrl = GazeController()
ctrl.set_focused(True)
ctrl.look_at(GAZE_LEFT, hold=2.0, fast=True)
print('Bat dau:', repr(ctrl._current))
prev = abs(ctrl._current[0])
moved = True
for i in range(40):
    ctrl.update(1/30)
    print('Frame', i, ':', repr([round(v, 3) for v in ctrl._current]))
    cur = abs(ctrl._current[0])
    if cur + 1e-6 < prev:
        moved = False
    prev = cur
final_x = ctrl._current[0]
near_left = abs(final_x - GAZE_LEFT[0]) < 0.6
print('Ket thuc:', repr([round(v, 3) for v in ctrl._current]))
print('[%s] gaze moved toward target (monotonic)' % ('PASS' if moved else 'FAIL'))
print('[%s] gaze reached near LEFT=%.1f (got %.2f)' % ('PASS' if near_left else 'FAIL', GAZE_LEFT[0], final_x))
ok = ok and moved and near_left

print()
print('=== Test ambient gaze ===')
ctrl2 = GazeController()
ctrl2.set_focused(False)
positions = set()
for i in range(180):
    ctrl2.update(1/30)
    positions.add((round(ctrl2._current[0], 1), round(ctrl2._current[1], 1)))
changed = len(positions) > 3
print('distinct gaze positions:', len(positions))
print('[%s] ambient gaze produces movement' % ('PASS' if changed else 'FAIL'))
ok = ok and changed

from face.gaze_controller import GAZE_MAX_X, GAZE_MAX_Y
ctrl3 = GazeController(); ctrl3.set_focused(False)
in_bounds = True
for i in range(300):
    ctrl3.update(1/30)
    gx, gy = ctrl3.gaze
    if abs(gx) > GAZE_MAX_X + 1e-6 or abs(gy) > GAZE_MAX_Y + 1e-6:
        in_bounds = False
print('[%s] gaze stays within eye bounds' % ('PASS' if in_bounds else 'FAIL'))
ok = ok and in_bounds

print()
print('ALL PASS' if ok else 'SOME TESTS FAILED')
sys.exit(0 if ok else 1)
