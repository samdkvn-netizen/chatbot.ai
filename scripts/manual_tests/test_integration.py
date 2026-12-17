import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from face.screen_face import FaceCanvas
from face.gaze_controller import GazeController, get_gaze_controller

print('Tất cả imports OK')

import math
from PySide6.QtWidgets import QApplication
app = QApplication([])

fc = FaceCanvas()
print('FaceCanvas tạo OK')

fc._gaze_controller.update(1/30)
gx, gy = fc._gaze_controller._current
print('Gaze sau update:', (gx, gy))
print('Gaze của FaceCanvas:', fc._gaze)

app.quit()
print('Test thành công!')
