"""Camera Perception — quan sát nhẹ bằng webcam laptop (chạy local).

Nguyên tắc:
- Chỉ ước lượng, không khẳng định cảm xúc thật; không nhận diện danh tính.
- Không ghi ảnh/video, không gửi gì lên Internet.
- Không gọi LLM. Chỉ phát sự kiện có cấu trúc cho Coordinator (berry_app).
- Chạy trong thread riêng, không chiếm GUI thread; nhường tài nguyên cho
  STT/Qwen/TTS (giới hạn FPS, hạ độ phân giải, nghỉ giữa các khung).

Phụ thuộc: OpenCV + numpy (đã có). Face detection dùng LBP cascade có sẵn
trong scikit-image nếu có (không bắt buộc cài thêm gì).

Nếu thiếu thư viện hoặc không mở được camera, module vẫn import được và
worker phát ``error`` thay vì làm sập ứng dụng.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)

cv2 = None  # type: ignore[assignment]
np = None  # type: ignore[assignment]
_CV_OK = (
    importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("numpy") is not None
)
_CV_LOCK = threading.Lock()


def _ensure_cv() -> bool:
    """Nạp OpenCV và numpy đúng một lần khi cần dùng thực tế."""
    global cv2, np, _CV_OK
    if cv2 is not None and np is not None:
        return True
    if not _CV_OK:
        return False
    with _CV_LOCK:
        if cv2 is not None and np is not None:
            return True
        try:
            import cv2 as _cv2
            import numpy as _np

            cv2 = _cv2
            np = _np
            _CV_OK = True
            return True
        except Exception:
            log.warning(
                "Không import được OpenCV (cv2); camera perception sẽ tắt. "
                "Cài opencv-python nếu cần tính năng camera.",
                exc_info=True,
            )
            cv2 = None  # type: ignore[assignment]
            np = None  # type: ignore[assignment]
            _CV_OK = False
            return False


class Expression(str):
    HAPPY = "happy"
    SAD = "sad"
    SURPRISED = "surprised"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


class Gesture(str):
    NONE = "none"
    HAND_PRESENT = "hand_present"
    RAISED_HAND = "raised_hand"
    WAVE = "wave"


@dataclass
class FacePosition:
    """Vị trí khuôn mặt tương đối trong khung hình."""

    x: float
    y: float
    area: float
    label: str


@dataclass
class PerceptionEvent:
    """Sự kiện có cấu trúc gửi cho Coordinator. KHÔNG chứa ảnh."""

    person_present: bool = False
    face_position: Optional[FacePosition] = None
    looking_toward_screen: bool = False
    expression: str = Expression.UNKNOWN
    expression_confidence: float = 0.0
    gesture: str = Gesture.NONE
    fps: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        pos = None
        if self.face_position is not None:
            pos = {
                "x": round(self.face_position.x, 3),
                "y": round(self.face_position.y, 3),
                "area": round(self.face_position.area, 4),
                "label": self.face_position.label,
            }
        return {
            "person_present": self.person_present,
            "face_position": pos,
            "looking_toward_screen": self.looking_toward_screen,
            "expression": self.expression,
            "expression_confidence": round(self.expression_confidence, 3),
            "gesture": self.gesture,
            "fps": round(self.fps, 2),
            "timestamp": self.timestamp,
        }


class FaceTracker:
    """Phát hiện + theo dõi khuôn mặt, ước lượng hướng nhìn gần đúng.

    Dùng LBP cascade (scikit-image) nếu có. Không cần mô hình DNN nặng.
    Theo dõi bằng "vùng quan tâm" (ROI) quanh vị trí cũ để giảm chi phí và
    ổn định vị trí qua các khung.
    """

    _SHARED_CASCADE = None
    _CASCADE_CHECKED = False
    _CASCADE_LOCK = threading.Lock()

    def __init__(self) -> None:
        self._cascade = None
        self._last_box = None
        self._lost = 0
        if not FaceTracker._CASCADE_CHECKED:
            with FaceTracker._CASCADE_LOCK:
                if not FaceTracker._CASCADE_CHECKED:
                    try:
                        from skimage.feature import Cascade
                        from skimage import data as _skdata

                        FaceTracker._SHARED_CASCADE = Cascade(
                            _skdata.lbp_frontal_face_cascade_filename()
                        )
                    except Exception:
                        FaceTracker._SHARED_CASCADE = None
                        log.info(
                            "Face cascade không khả dụng; face detection sẽ tắt.",
                            exc_info=True,
                        )
                    FaceTracker._CASCADE_CHECKED = True
        self._cascade = FaceTracker._SHARED_CASCADE

    @property
    def available(self) -> bool:
        return self._cascade is not None

    def detect(self, gray):
        """Trả về box (x, y, w, h) lớn nhất hoặc ``None``."""
        if self._cascade is None or gray is None:
            return None
        h, w = gray.shape[:2]
        min_size = max(24, int(min(w, h) * 0.15))
        max_size = int(min(w, h) * 0.95)
        try:
            found = self._cascade.detect_multi_scale(
                img=gray,
                scale_factor=1.2,
                step_ratio=1.25,
                min_size=(min_size, min_size),
                max_size=(max_size, max_size),
            )
        except Exception:
            log.debug("Cascade detect_multi_scale lỗi trên khung hình", exc_info=True)
            return None
        if not found:
            self._lost += 1
            if self._lost > 6:
                self._last_box = None
            return None
        best = max(found, key=lambda d: d["width"] * d["height"])
        self._lost = 0
        box = (
            int(best["c"]),
            int(best["r"]),
            int(best["width"]),
            int(best["height"]),
        )
        self._last_box = box
        return box

    def estimate_gaze(self, box, frame_shape) -> tuple[bool, FacePosition]:
        """Ước lượng hướng nhìn gần đúng từ vị trí khuôn mặt.

        Không có landmark mắt nên chỉ suy ra "nhìn về màn hình" khi khuôn mặt
        gần trung tâm và đủ lớn — đây là ước lượng thô, không phải khẳng định.
        """
        fh, fw = frame_shape[:2]
        x, y, w, h = box
        cx = (x + w / 2.0) / fw
        cy = (y + h / 2.0) / fh
        area = (w * h) / float(fw * fh)
        if cx < 0.38:
            label = "left"
        elif cx > 0.62:
            label = "right"
        else:
            label = "center"
        pos = FacePosition(x=cx, y=cy, area=area, label=label)
        looking = label == "center" and area >= 0.03 and 0.15 <= cy <= 0.85
        return looking, pos


class ExpressionEstimator:
    """Ước lượng biểu cảm thô từ vùng khuôn mặt, có bộ lọc chống nhấp nháy.

    Cách tiếp cận nhẹ (không cần mô hình):
    - Tách vùng miệng và vùng mắt trong box khuôn mặt.
    - HAPPY: miệng có độ tương phản ngang cao (khoé miệng nhếch).
    - SURPRISED: độ tương phản dọc cao (miệng há) + mắt mở.
    - SAD: miệng ít tương phản + vùng mắt tối.
    - NEUTRAL: còn lại.
    Đây là ước lượng thô; độ tin cậy thấp -> UNKNOWN.
    """

    def __init__(self, smoothing: int = 5) -> None:
        self._history: list[str] = []
        self._smoothing = max(1, smoothing)

    @staticmethod
    def _region_stats(gray, x, y, w, h) -> tuple[float, float]:
        if not _ensure_cv():
            return 0.0, 0.0
        h_img, w_img = gray.shape[:2]
        x0 = max(0, min(w_img - 1, x))
        y0 = max(0, min(h_img - 1, y))
        x1 = max(x0 + 1, min(w_img, x + w))
        y1 = max(y0 + 1, min(h_img, y + h))
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return 0.0, 0.0
        gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.abs(gx).mean()), float(np.abs(gy).mean())

    def estimate(self, gray, box) -> tuple[str, float]:
        if gray is None or box is None:
            return Expression.UNKNOWN, 0.0
        x, y, w, h = box
        mx, my = x + int(w * 0.2), y + int(h * 0.58)
        mw, mh = int(w * 0.6), int(h * 0.34)
        ex, ey = x + int(w * 0.15), y + int(h * 0.18)
        ew, eh = int(w * 0.7), int(h * 0.28)
        m_hx, m_hy = self._region_stats(gray, mx, my, mw, mh)
        e_hx, e_hy = self._region_stats(gray, ex, ey, ew, eh)

        mouth_ratio = m_hx / (m_hy + 1e-6)
        eye_ratio = e_hy / (e_hx + 1e-6)

        label = Expression.NEUTRAL
        conf = 0.35
        if mouth_ratio > 1.25 and m_hx > 15:
            label, conf = Expression.HAPPY, min(0.85, 0.45 + mouth_ratio / 6.0)
        elif mouth_ratio < 0.75 and eye_ratio > 1.7:
            label, conf = Expression.SURPRISED, min(0.8, 0.4 + eye_ratio / 10.0)
        elif mouth_ratio < 0.65 and m_hx < 25:
            label, conf = Expression.SAD, 0.4
        else:
            label, conf = Expression.NEUTRAL, 0.5

        self._history.append(label)
        if len(self._history) > self._smoothing:
            self._history.pop(0)
        stable = max(set(self._history), key=self._history.count)
        ratio = self._history.count(stable) / len(self._history)
        if ratio < 0.6:
            return Expression.UNKNOWN, conf * ratio
        return stable, conf * ratio


class GestureDetector:
    """Phát hiện bàn tay + vẫy tay bằng chuyển động da vùng trên khung hình.

    Không có MediaPipe nên dùng ước lượng nhẹ: phát hiện vùng da lớn ở nửa
    trên khung và theo dõi dao động ngang của nó theo thời gian. Vẫy tay chỉ
    kích hoạt khi có đủ số lần đổi chiều ngang ổn định trong cửa sổ thời gian
    -> tránh nhận nhầm chuyển động thông thường.
    """

    _SKIN_LOWER = None
    _SKIN_UPPER = None

    def __init__(self, wave_min_reversals: int = 3, window_s: float = 1.4) -> None:
        self._prev_cx: Optional[float] = None
        self._prev_dir = 0
        self._reversals: list[float] = []
        self._wave_min_reversals = wave_min_reversals
        self._window_s = window_s
        self._last_wave_ts = float("-inf")

    @classmethod
    def _skin_mask(cls, bgr):
        if not _ensure_cv():
            return None
        if cls._SKIN_LOWER is None:
            cls._SKIN_LOWER = np.array([0, 133, 77], dtype=np.uint8)
            cls._SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, cls._SKIN_LOWER, cls._SKIN_UPPER)
        mask = cv2.medianBlur(mask, 5)
        return mask

    def detect(self, bgr, now: float) -> tuple[str, Optional[float]]:
        """Trả về (gesture, hand_cx_normalized)."""
        if (
            bgr is None
            or getattr(bgr, "ndim", 0) != 3
            or bgr.shape[0] < 2
            or bgr.shape[1] < 2
            or bgr.shape[2] != 3
        ):
            return Gesture.NONE, None
        h, w = bgr.shape[:2]
        top_bgr = bgr[: max(1, int(h * 0.6)), :]
        top = self._skin_mask(top_bgr)
        if top is None:
            return Gesture.NONE, None
        total = top.shape[0] * top.shape[1]
        skin_ratio = float(np.count_nonzero(top)) / float(total or 1)
        if skin_ratio < 0.02:
            self._prev_cx = None
            self._prev_dir = 0
            self._reversals.clear()
            return Gesture.NONE, None

        _ys, xs = np.nonzero(top)
        cx = float(xs.mean()) / float(w) if xs.size else None
        gesture = Gesture.HAND_PRESENT
        if cx is not None and self._prev_cx is not None:
            dx = cx - self._prev_cx
            if abs(dx) > 0.03:
                direction = 1 if dx > 0 else -1
                if self._prev_dir != 0 and direction != self._prev_dir:
                    self._reversals.append(now)
                self._prev_dir = direction
        if cx is not None:
            self._prev_cx = cx
        self._reversals = [t for t in self._reversals if now - t <= self._window_s]
        if len(self._reversals) >= self._wave_min_reversals and now - self._last_wave_ts > 2.5:
            self._last_wave_ts = now
            return Gesture.WAVE, cx
        return gesture, cx


class CameraPerception:
    """Điều khiển webcam + xử lý trong thread riêng.

    Sử dụng:
        cam = CameraPerception(on_event=callback)
        cam.start()      # mở camera + bắt đầu thread
        ...
        cam.stop()       # dừng thread + giải phóng camera

    ``on_event`` được gọi trong thread xử lý với ``PerceptionEvent`` mỗi khi
    có thay đổi có ý nghĩa (hiện diện, cảm xúc ổn định, cử chỉ). KHÔNG gọi
    mỗi khung hình.
    """

    def __init__(
        self,
        on_event=None,
        *,
        fps: float = 6.0,
        process_width: int = 320,
        camera_index: int = 0,
        emit_interval_s: float = 0.6,
    ) -> None:
        self._on_event = on_event
        self._fps = max(1.0, min(15.0, float(fps)))
        self._process_width = max(160, min(640, int(process_width)))
        self._camera_index = int(camera_index)
        self._emit_interval = max(0.2, float(emit_interval_s))

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._cap = None
        self._running = False
        self._lock = threading.Lock()

        self._face = None
        self._expr = None
        self._gesture = None

        self._last_present: Optional[bool] = None
        self._last_expression = Expression.UNKNOWN
        self._last_gesture_emit_ts = 0.0
        self._last_emit_ts = 0.0
        self._fps_ema = 0.0

    @property
    def running(self) -> bool:
        return self._running

    @staticmethod
    def available() -> bool:
        return _CV_OK

    def start(self) -> bool:
        """Mở camera và bắt đầu thread. Trả về True nếu đã khởi động."""
        if not _ensure_cv():
            self._emit_error("OpenCV chưa được cài; không thể mở camera.")
            return False
        with self._lock:
            if self._running:
                return True
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, daemon=True, name="berry-camera"
            )
            self._running = True
            self._thread.start()
        return True

    def stop(self) -> None:
        """Dừng thread và giải phóng thiết bị camera."""
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=3.0)
        with self._lock:
            self._running = False
            self._thread = None
        self._release_camera()

    def _release_camera(self) -> None:
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                log.exception("Không giải phóng được camera")

    def _emit_error(self, message: str) -> None:
        log.warning("Camera: %s", message)
        cb = self._on_event
        if cb is not None:
            try:
                cb({"type": "error", "message": message})
            except Exception:
                log.exception("on_event(error) lỗi")

    def _open_camera(self):
        cap = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._camera_index)
        return cap

    def _run(self) -> None:
        try:
            self._face = FaceTracker()
            self._expr = ExpressionEstimator()
            self._gesture = GestureDetector()
        except Exception:
            log.exception("Không khởi tạo được bộ ước lượng")

        if self._stop.is_set():
            self._face = None
            self._expr = None
            self._gesture = None
            self._running = False
            return

        cap = self._open_camera()
        if cap is None or not cap.isOpened():
            self._release_camera()
            self._running = False
            self._emit_error("Không mở được camera (có thể đang bị ứng dụng khác dùng).")
            return
        self._cap = cap
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            log.debug("Không đặt được CAP_PROP_BUFFERSIZE cho camera", exc_info=True)

        frame_interval = 1.0 / self._fps
        next_frame = time.perf_counter()
        last_processed: float | None = None

        try:
            while not self._stop.is_set():
                now = time.perf_counter()
                if now < next_frame:
                    if self._stop.wait(next_frame - now):
                        break
                    continue
                next_frame = now + frame_interval

                ok, frame = cap.read()
                if not ok or frame is None:
                    if self._stop.wait(0.2):
                        break
                    continue

                self._process_frame(frame, now)

                if last_processed is not None:
                    dt = now - last_processed
                    if 0.01 < dt < 2.0:
                        inst = 1.0 / dt
                        self._fps_ema = inst if self._fps_ema == 0 else (
                            self._fps_ema * 0.8 + inst * 0.2
                        )
                last_processed = now
        except Exception:
            log.exception("Vòng lặp camera lỗi")
        finally:
            self._release_camera()
            self._face = None
            self._expr = None
            self._gesture = None
            self._running = False
            self._emit_presence(False, None, False)

    def _process_frame(self, frame, now: float) -> None:
        h, w = frame.shape[:2]
        scale = self._process_width / float(w) if w > 0 else 1.0
        if scale < 1.0:
            small = cv2.resize(frame, (self._process_width, int(h * scale)))
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        box = None
        if self._face is not None and self._face.available:
            box = self._face.detect(gray)

        present = box is not None
        position = None
        looking = False
        if present:
            looking, position = self._face.estimate_gaze(box, small.shape)

        expression = Expression.UNKNOWN
        conf = 0.0
        if present and self._expr is not None:
            expression, conf = self._expr.estimate(gray, box)

        gesture = Gesture.NONE
        if self._gesture is not None:
            gesture, _ = self._gesture.detect(small, now)

        presence_changed = present != self._last_present
        if presence_changed:
            self._emit_presence(present, position, looking)
            self._last_present = present

        expr_changed = (
            expression != self._last_expression
            and expression != Expression.UNKNOWN
        )
        gesture_changed = gesture in (Gesture.RAISED_HAND, Gesture.WAVE)

        should_emit = False
        if expr_changed or gesture_changed:
            should_emit = True
        elif now - self._last_emit_ts >= self._emit_interval:
            should_emit = True

        if should_emit:
            self._last_emit_ts = now
            self._last_expression = expression
            event = PerceptionEvent(
                person_present=present,
                face_position=position,
                looking_toward_screen=looking,
                expression=expression if expression != Expression.UNKNOWN else self._last_expression,
                expression_confidence=conf,
                gesture=gesture,
                fps=self._fps_ema,
            )
            self._dispatch(event)

    def _emit_presence(self, present, position, looking) -> None:
        event = PerceptionEvent(
            person_present=present,
            face_position=position,
            looking_toward_screen=looking,
            expression=Expression.UNKNOWN,
            fps=self._fps_ema,
        )
        self._dispatch(event, force_presence=True)

    def _dispatch(self, event: PerceptionEvent, force_presence: bool = False) -> None:
        cb = self._on_event
        if cb is None:
            return
        payload = event.to_dict()
        if force_presence:
            payload["presence_changed"] = True
        try:
            cb(payload)
        except Exception:
            log.exception("on_event(camera) lỗi")
