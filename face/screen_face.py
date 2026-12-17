"""Giao diện nhân vật "màn hình neon" của Berry.

Thiết kế gồm hai phần:

* Phần hình học thuần Python (không import Qt) sinh ra các lệnh vẽ cho 21
  biểu cảm, 4 kiểu mắt và các hành động ngẫu nhiên. Nhờ vậy có thể kiểm thử
  mà không cần mở cửa sổ.
* Phần Qt gồm ``FaceCanvas`` (widget chỉ vẽ khuôn mặt) và
  ``ScreenFaceWindow`` (cửa sổ độc lập để chạy thử nhanh).

``FaceCanvas`` được ``berry_app.BerryWindow`` nhúng vào cửa sổ chính. Nó không
tự tạo cửa sổ, không tự thoát ứng dụng và không xử lý phím tắt toàn cục.
"""

from __future__ import annotations

import math
import random
import sys
import time
from datetime import datetime
from functools import lru_cache

from .gaze_controller import (
    GazeController,
    get_gaze_controller,
    reset_gaze_controller,
    GAZE_CENTER,
    GAZE_MAX_X,
    GAZE_MAX_Y,
    EMOTION_PRESETS,
    DEFAULT_EMOTION,
    ALL_GAZE,
)
from .blink_controller import (
    BlinkController,
    get_blink_controller,
    reset_blink_controller,
    VALID_TYPES as BLINK_TYPES,
)


EXPRESSIONS = {
    "binh_thuong": ("Bình thường", "#4FB4FF"),
    "vui": ("Vui", "#6EE7B7"),
    "nhac_nho": ("Nhắc nhở", "#FFC24D"),
    "lo_lang": ("Lo lắng", "#FF7A59"),
    "buon_ngu": ("Buồn ngủ", "#6D8BFF"),
    "dong_cam": ("Đồng cảm", "#7AD7FF"),
    "dang_nghi": ("Đang nghĩ", "#4FB4FF"),
    "tim": ("Yêu thích", "#FF4D7A"),
    "sao": ("Lấp lánh", "#7AE0FF"),
    "xoay": ("Choáng", "#4FB4FF"),
    "gian": ("Giận", "#FF4D4D"),
    "khoc": ("Khóc", "#4FB4FF"),
    "ngac_nhien": ("Ngạc nhiên", "#4FB4FF"),
    "nheo": ("Cười to", "#6EE7B7"),
    "nhay_mat": ("Nháy mắt", "#C084FC"),
    "ngai": ("Ngại ngùng", "#FF8FB1"),
    "ngu": ("Ngủ", "#6D8BFF"),
    "le_luoi": ("Lè lưỡi", "#4FD1FF"),
    "buon": ("Buồn", "#5B8CFF"),
    "met_moi": ("Mệt mỏi", "#8FA3B8"),
    "tu_tin": ("Tự tin", "#C084FC"),
    "quan_tam": ("Quan tâm", "#7AD7FF"),
    "tinh_nghich": ("Tinh nghịch", "#FFD24D"),
    "hao_hung": ("Phấn khích", "#FFB84D"),
    "to_mo": ("Tò mò", "#7AE0FF"),
    "lang_nghe": ("Lắng nghe", "#4FB4FF"),
    "binh": ("Điềm tĩnh", "#4FB4FF"),
    "cuoi_tinh_nghich": ("Cười tinh nghịch", "#FFD24D"),
    "doi_may": ("Đôi mày phản đối", "#7AE0FF"),
    "dac_y": ("Đắc ý", "#C084FC"),
    "hoai_nghi": ("Hoài nghi", "#7AD7FF"),
    "kien_quyet": ("Kiên quyết", "#FF7A59"),
    "gian_doi": ("Hờn dỗi vui vẻ", "#FF8FB1"),
}
ORDER = list(EXPRESSIONS)
KEYS = "1234567890QWERTYUIOPAFJCVBN"
DEFAULT = "binh_thuong"
EYE_DY = -4.0
MOUTH_Y = 21.0

CANONICAL_EXPRESSIONS: dict[str, str] = {
    "NEUTRAL": "binh_thuong",
    "HAPPY": "vui",
    "EXCITED": "hao_hung",
    "CURIOUS": "to_mo",
    "THINKING": "dang_nghi",
    "SURPRISED": "ngac_nhien",
    "SAD": "buon",
    "CARING": "quan_tam",
    "EMPATHETIC": "dong_cam",
    "LOVE": "tim",
    "AFFECTION": "tim",
    "PLAYFUL": "tinh_nghich",
    "SHY": "ngai",
    "EMBARRASSED": "ngai",
    "ANGRY": "gian",
    "CONFUSED": "xoay",
    "PROUD": "tu_tin",
    "SLEEPY": "buon_ngu",
    "LISTENING": "lang_nghe",
    "LISTENING_HAPPY": "vui",
    "LISTENING_SAD": "quan_tam",
    "LISTENING_CURIOUS": "to_mo",
    "LISTENING_SURPRISED": "ngac_nhien",
    "PROCESSING": "dang_nghi",
    "INTERRUPTED": "lang_nghe",
    "SPEAKING": "binh_thuong",
    "LAM_NUNG": "tim",
    "NGHI_NGOI": "dang_nghi",
    "NGAI_NGUNG": "ngai",
}

PRIORITY_CONVERSATION = 50
PRIORITY_SPEAKING = 40
PRIORITY_INSTANT = 30
PRIORITY_IDLE_STATE = 20
PRIORITY_AMBIENT = 10

_CLOSED_EYE_EXPRESSIONS = frozenset(
    {"vui", "nheo", "ngu", "buon", "gian", "nhay_mat", "khoc", "dong_cam"}
)


def resolve_expression(name: str | None) -> str:
    """Chuẩn hóa tên biểu cảm (chấp nhận cả key tiếng Việt và 12 tên chuẩn)."""
    if isinstance(name, str):
        clean = name.strip()
        if clean in EXPRESSIONS:
            return clean
        upper = clean.upper()
        if upper in CANONICAL_EXPRESSIONS:
            return CANONICAL_EXPRESSIONS[upper]
        lower = clean.lower()
        if lower in EXPRESSIONS:
            return lower
    return DEFAULT


PUPIL_DIRECTIONS: dict[str, tuple[float, float]] = {
    "LOOK_FORWARD": (0.0, 0.0),
    "LOOK_CENTER": (0.0, 0.0),
    "LOOK_LEFT": (-4.5, 0.0),
    "LOOK_RIGHT": (4.5, 0.0),
    "LOOK_UP": (0.0, -2.5),
    "LOOK_DOWN": (0.0, 2.5),
}

MOUTH_SHAPES: dict[str, str] = {
    "binh_thuong": "NEUTRAL",
    "binh": "NEUTRAL",
    "lang_nghe": "NEUTRAL",
    "nhac_nho": "NEUTRAL",
    "dang_nghi": "NEUTRAL",
    "vui": "SMILE",
    "dong_cam": "SMILE",
    "quan_tam": "SMILE",
    "nhay_mat": "SMILE",
    "tim": "SMILE",
    "hao_hung": "BIG_SMILE",
    "nheo": "BIG_SMILE",
    "sao": "BIG_SMILE",
    "buon": "SAD",
    "gian": "SAD",
    "khoc": "SAD",
    "lo_lang": "SAD",
    "xoay": "SAD",
    "met_moi": "SAD",
    "ngai": "SAD",
    "to_mo": "OPEN",
    "buon_ngu": "OPEN",
    "ngu": "OPEN",
    "le_luoi": "OPEN",
    "ngac_nhien": "SURPRISED",
    "tinh_nghich": "PLAYFUL",
    "tu_tin": "PLAYFUL",
    "cuoi_tinh_nghich": "PLAYFUL",
    "doi_may": "PLAYFUL",
    "dac_y": "PLAYFUL",
    "hoai_nghi": "NEUTRAL",
    "kien_quyet": "NEUTRAL",
    "gian_doi": "SAD",
}


def mouth_shape_for(name: str, speaking: bool = False) -> str:
    """Trả về tên hình dạng miệng chuẩn cho biểu cảm ``name``."""
    if speaking:
        return "TALKING"
    resolved = resolve_expression(name)
    return MOUTH_SHAPES.get(resolved, "NEUTRAL")

EXPRESSION_TO_GAZE = {
    "binh_thuong": "IDLE",
    "vui": "HAPPY",
    "nheo": "HAPPY",
    "nhay_mat": "PLAYFUL",
    "sao": "EXCITED",
    "tu_tin": "PROUD",
    "tim": "AFFECTIONATE",
    "nhac_nho": "ATTENTIVE",
    "lo_lang": "WORRIED",
    "buon_ngu": "SLEEPY",
    "ngu": "DROWSY",
    "met_moi": "DROWSY",
    "dong_cam": "AFFECTIONATE",
    "quan_tam": "AFFECTIONATE",
    "dang_nghi": "THINKING",
    "xoay": "CONFUSED",
    "gian": "ANGRY",
    "khoc": "SAD",
    "buon": "SAD",
    "ngac_nhien": "SURPRISED",
    "ngai": "SHY",
    "le_luoi": "PLAYFUL",
    "tinh_nghich": "PLAYFUL",
    "hao_hung": "EXCITED",
    "to_mo": "CURIOUS",
    "lang_nghe": "ATTENTIVE",
    "binh": "RELAXED",
    "cuoi_tinh_nghich": "PLAYFUL",
    "doi_may": "CURIOUS",
    "dac_y": "PROUD",
    "hoai_nghi": "SUSPICIOUS",
    "kien_quyet": "FOCUSED",
    "gian_doi": "PLAYFUL",
}

TRANSITION_SECONDS = 0.18


def poly(points, closed=True):
    ops = [("M", *points[0])] + [("L", *p) for p in points[1:]]
    return ops + [("Z",)] if closed else ops


@lru_cache(maxsize=64)
def _unit_arc_pts(a0: float, a1: float, n: int) -> tuple[tuple[float, float], ...]:
    """Lưu bảng (cos, sin) đơn vị để tránh tính lại hàng chục nghìn phép lượng giác/giây."""
    step = (a1 - a0) / n
    return tuple((math.cos(a0 + step * i), math.sin(a0 + step * i)) for i in range(n + 1))


def ellipse_pts(cx, cy, rx, ry, a0=0.0, a1=2 * math.pi, n=36):
    return [(cx + rx * c, cy + ry * s) for c, s in _unit_arc_pts(a0, a1, n)]


def circle(cx, cy, r):
    return poly(ellipse_pts(cx, cy, r, r)[:-1])


def oval(cx, cy, rx, ry):
    return poly(ellipse_pts(cx, cy, rx, ry)[:-1])


def rrect(x, y, w, h, r):
    """Hình chữ nhật bo góc bằng đường cong bậc hai."""
    r = max(0.0, min(r, w / 2, h / 2))
    return [
        ("M", x + r, y),
        ("L", x + w - r, y),
        ("Q", x + w, y, x + w, y + r),
        ("L", x + w, y + h - r),
        ("Q", x + w, y + h, x + w - r, y + h),
        ("L", x + r, y + h),
        ("Q", x, y + h, x, y + h - r),
        ("L", x, y + r),
        ("Q", x, y, x + r, y),
        ("Z",),
    ]


def bar(cx, cy, w, h):
    return rrect(cx - w / 2, cy - h / 2, w, h, w * 0.45)


_HEART_UNIT_PTS: tuple[tuple[float, float], ...] = tuple(
    (
        16.0 * math.sin(2.0 * math.pi * i / 48) ** 3 / 32.0,
        -(
            13.0 * math.cos(2.0 * math.pi * i / 48)
            - 5.0 * math.cos(4.0 * math.pi * i / 48)
            - 2.0 * math.cos(6.0 * math.pi * i / 48)
            - math.cos(8.0 * math.pi * i / 48)
        )
        / 32.0,
    )
    for i in range(48)
)

_STAR4_UNIT_PTS: tuple[tuple[float, float], ...] = tuple(
    (
        (1.0 if i % 2 == 0 else 0.26) * math.cos(-math.pi / 2 + i * math.pi / 4),
        (1.0 if i % 2 == 0 else 0.26) * math.sin(-math.pi / 2 + i * math.pi / 4),
    )
    for i in range(8)
)


def heart(cx, cy, size):
    y_off = cy + size * 0.03
    return poly([(cx + ux * size, y_off + uy * size) for ux, uy in _HEART_UNIT_PTS])


def star4(cx, cy, r):
    return poly([(cx + ux * r, cy + uy * r) for ux, uy in _STAR4_UNIT_PTS])


def spiral(cx, cy, r, turns, rot):
    pts = []
    n = int(turns * 24)
    for i in range(n + 1):
        t = turns * 2 * math.pi * i / n
        rr = r * i / n
        pts.append((cx + rr * math.cos(t + rot), cy + rr * math.sin(t + rot)))
    return poly(pts, closed=False)


def drop(cx, cy, s):
    """Giọt nước: đỉnh nhọn ở trên, thân tròn ở dưới."""
    return [
        ("M", cx, cy - s),
        ("Q", cx - s * 0.9, cy, cx - s * 0.75, cy + s * 0.55),
        ("Q", cx, cy + s * 1.5, cx + s * 0.75, cy + s * 0.55),
        ("Q", cx + s * 0.9, cy, cx, cy - s),
        ("Z",),
    ]


def shift(ops, dx, dy):
    """Dịch một hình đi (dx, dy)."""
    out = []
    for op in ops:
        if op[0] == "Z":
            out.append(op)
        else:
            c = list(op[1:])
            for i in range(0, len(c), 2):
                c[i] += dx
                c[i + 1] += dy
            out.append((op[0], *c))
    return out


def S(ops, fill=False, w=4.0, color=None, alpha=1.0, grad=None, halo=True):
    """Một hình để vẽ.

    ``grad`` = (độ sáng đầu trên, độ sáng đầu dưới), mỗi số từ -1 (tối) đến
    +1 (sáng). ``halo=False`` thì không vẽ quầng sáng (dùng cho đốm trắng).
    """
    return {
        "ops": ops,
        "fill": fill,
        "w": w,
        "color": color,
        "alpha": alpha,
        "grad": grad,
        "halo": halo,
    }


EYE_STYLES = {
    "phang": "Phẳng (neon đơn giản)",
    "long_lanh": "Long lanh",
    "dong_tu": "Có đồng tử",
    "lap_lanh": "Lấp lánh",
}
EYE_STYLE = "dong_tu"
PUPIL = "#07142A"
WHITE = "#FFFFFF"


def eye(ex, cy, h, k, t, s, style, wbar=7.5, params=None):
    """Một con mắt dạng bầu dục cao h (khi mở), độ mở k, trái/phải s (-1/+1).

    ``params`` = dict tham số ánh mắt (từ gaze controller):
    gaze (gx,gy), pupil_scale, eyelid_top/bottom/tilt, asymmetry_offset.
    Khi params = None, mắt vẽ như bản gốc (tương thích ngược).
    """
    if style not in EYE_STYLES:
        style = EYE_STYLE
    if style == "phang":
        return [S(bar(ex, cy, wbar, h * k), fill=True)]
    ry = h * 0.52 * k + 0.4
    rx = 8.4
    out = [S(oval(ex, cy, rx, ry), fill=True, grad=(-0.30, 0.50))]
    if k < 0.5:
        return out
    tw = 0.75 + 0.25 * math.sin(t * 3.0 + s)
    sc = min(1.0, ry / 13.0)
    p = params or {}
    gx, gy = p.get("gaze", (0.0, 0.0))
    pupil_scale = p.get("pupil_scale", 1.0)
    eyelid_top = p.get("eyelid_top", 0.0)
    eyelid_bottom = p.get("eyelid_bottom", 0.0)
    eyelid_tilt = p.get("eyelid_tilt", 0.0)
    lift = eyelid_top * h * 0.30
    drop_ = eyelid_bottom * h * 0.20
    tilt = eyelid_tilt * 3.5 * s
    if style == "long_lanh":
        out.append(
            S(
                oval(ex + gx - 2.8 + tilt * 0.3, cy + gy - ry * 0.42, 2.6, 3.4 * sc),
                fill=True,
                color=WHITE,
                alpha=0.95,
                halo=False,
            )
        )
        out.append(
            S(
                circle(ex + gx + 3.0, cy + gy + ry * 0.40, 1.5),
                fill=True,
                color=WHITE,
                alpha=0.85 * tw,
                halo=False,
            )
        )
        return out
    pr = (5.4 if style == "dong_tu" else 6.3) * pupil_scale
    out.append(
        S(
            oval(ex + gx, cy + gy + ry * 0.08, pr, ry * 0.68 * pupil_scale),
            fill=True,
            color=PUPIL,
            alpha=0.92,
            halo=False,
        )
    )
    if style == "lap_lanh":
        out.append(
            S(
                poly(ellipse_pts(ex + gx, cy + gy + ry * 0.52, 5.0 * pupil_scale, ry * 0.28, 0, math.pi)),
                fill=True,
                color=WHITE,
                alpha=0.28,
                halo=False,
            )
        )
    out.append(
        S(
            circle(ex + gx - 2.4, cy + gy - ry * 0.38, 3.0 * (0.7 + 0.3 * sc) * pupil_scale),
            fill=True,
            color=WHITE,
            alpha=0.97,
            halo=False,
        )
    )
    out.append(
        S(
            circle(ex + gx + 2.6, cy + gy + ry * 0.34, 1.6 * pupil_scale),
            fill=True,
            color=WHITE,
            alpha=0.85 * tw,
            halo=False,
        )
    )
    if style == "lap_lanh":
        r = (2.4 + 0.7 * math.sin(t * 4 + s * 2)) * sc
        out.append(
            S(
                star4(ex + gx + 3.4, cy + gy - ry * 0.05, r),
                fill=True,
                color=WHITE,
                alpha=0.9,
                halo=False,
            )
        )
    if eyelid_top > 0.02 or eyelid_top < -0.02:
        top_y = cy - ry + lift
        out.append(
            S(
                poly(
                    ellipse_pts(ex + gx * 0.6, top_y + lift * 0.3, rx * 0.98, abs(lift) + 0.8, 0, math.pi),
                    closed=False,
                ),
                w=2.6,
            )
        )
    if eyelid_bottom > 0.02:
        bot_y = cy + ry - drop_
        out.append(
            S(
                poly(
                    ellipse_pts(ex + gx * 0.6, bot_y, rx * 0.95, drop_ + 0.6, math.pi, 2 * math.pi),
                    closed=False,
                ),
                w=2.2,
            )
        )
    if abs(tilt) > 0.05:
        out.append(
            S(
                poly([(ex - rx * 0.9 + tilt, cy - ry * 0.72),
                      (ex + rx * 0.9 + tilt, cy - ry * 0.72 - tilt * 0.7)],
                     closed=False),
                w=1.8,
                alpha=0.8,
            )
        )
    return out


def zzz(t):
    """Ba chữ z nhỏ bay lên, sáng dần rồi tắt lần lượt."""
    out = []
    for i, (x, y, s) in enumerate([(22, -12, 4.0), (29, -19, 5.5), (36, -27, 7.0)]):
        a = 0.25 + 0.75 * (0.5 + 0.5 * math.sin(t * 2.2 - i * 1.1))
        out.append(
            S(
                poly([(x, y), (x + s, y), (x, y + s), (x + s, y + s)], closed=False),
                w=1.6,
                alpha=a,
            )
        )
    return out



def m_smile(w=12, depth=4, wid=3.2):
    """Cười mỉm (depth > 0) hoặc mếu (depth < 0)."""
    y = MOUTH_Y
    return [S([("M", -w / 2, y), ("Q", 0, y + depth * 2, w / 2, y)], w=wid)]


def m_flat(w=9):
    return [S(poly([(-w / 2, MOUTH_Y), (w / 2, MOUTH_Y)], closed=False), w=3.2)]


def m_open(w=20, h=9, tongue=False):
    """Cười há miệng: nửa elip phía dưới, đặc."""
    y = MOUTH_Y - 2
    out = [S(poly(ellipse_pts(0, y, w / 2, h, 0, math.pi)), fill=True)]
    if tongue:
        out.append(S(oval(2, y + h * 0.78, 4.2, 3.2), fill=True, color="#FF6B8B"))
    return out


def m_o(rx=4.0, ry=5.0):
    return [S(oval(0, MOUTH_Y + 1, rx, ry), fill=True)]


def m_wavy(w=14, amp=1.8, t=0.0):
    pts = []
    n = 14
    for i in range(n + 1):
        u = i / n
        pts.append((-w / 2 + w * u, MOUTH_Y + amp * math.sin(u * 3 * math.pi + t * 6)))
    return [S(poly(pts, closed=False), w=3.0)]


def m_cat(w=14, d=3.5):
    y = MOUTH_Y
    return [
        S(
            [("M", -w / 2, y), ("Q", -w / 4, y + d * 2, 0, y),
             ("Q", w / 4, y + d * 2, w / 2, y)],
            w=3.0,
        )
    ]


def m_smirk():
    y = MOUTH_Y
    return [S([("M", -6, y + 2), ("Q", 3, y + 7, 9, y - 2)], w=3.2)]


def m_talk(t, mood=None, mouth_open=None):
    """Miệng đang nói: đồng bộ theo biên độ âm thanh (``mouth_open`` 0..1) hoặc
    nhịp phát âm dự phòng khi không có dữ liệu âm lượng.

    Điều chỉnh độ rộng/độ cong nhẹ theo cảm xúc (``mood``) để không làm mất sắc thái
    khuôn mặt khi Berry đang nói, và trả về miệng gốc khi ``speaking=False``.
    """
    if mouth_open is not None:
        open_ = max(0.0, min(1.0, float(mouth_open)))
        if open_ <= 0.04:
            if mood in ("vui", "hao_hung", "nheo", "sao", "tinh_nghich", "nhay_mat"):
                return m_smile(11, 2.2)
            if mood in ("buon", "lo_lang", "khoc"):
                return m_smile(10, -1.5)
            return m_flat(9)
    else:
        wave = 0.5 + 0.5 * math.sin(t * 9.5 + 0.6) * math.sin(t * 3.7)
        open_ = max(0.0, min(1.0, wave))
    if mood in ("vui", "hao_hung", "nheo", "sao", "tinh_nghich", "nhay_mat"):
        rx = 6.2 + 1.6 * open_
        height = 1.1 + 5.0 * open_
        cy = MOUTH_Y + 0.5
    elif mood in ("buon", "lo_lang", "khoc", "quan_tam", "dong_cam"):
        rx = 4.8 + 1.0 * open_
        height = 0.9 + 3.8 * open_
        cy = MOUTH_Y + 1.2
    else:
        rx = 5.4 + 1.5 * open_
        height = 1.0 + 4.8 * open_
        cy = MOUTH_Y + 1.0
    return [S(oval(0, cy, rx, height), fill=True)]



def build(name, t=0.0, k=1.0, speaking=False, eye_style=None, eye_params=None,
          blink=None, mouth_open=None):
    """Trả về danh sách hình của biểu cảm ``name``.

    ``t`` = thời gian (giây) cho hoạt ảnh; ``k`` = độ mở mắt 0.08..1 (chớp
    mắt); ``speaking=True`` thì thay miệng bằng miệng mấp máy.
    ``eye_params`` = dict tham số ánh mắt (gaze, pupil, eyelid, openness...).
    ``blink`` = (open_left, open_right) từng mắt từ BlinkController 0..1.
    Khi None, vẽ như bản gốc.
    """
    if name not in EXPRESSIONS:
        name = DEFAULT
    k = max(0.08, min(1.0, k))
    st = eye_style or EYE_STYLE
    p = eye_params or {}
    openness = max(0.35, min(1.25, p.get("eye_openness", 1.0)))
    if blink is not None:
        ol, orr = blink
        k_left = k * max(0.08, min(1.0, ol))
        k_right = k * max(0.08, min(1.0, orr))
    else:
        k_left = k_right = k
    k_eff = max(0.08, min(1.0, k)) * openness
    gaze = p.get("gaze", (0.0, 0.0))
    p_right = dict(p, gaze=gaze, asymmetry_offset=p.get("asymmetry_offset", 0.0))
    p_left = dict(p, gaze=gaze, asymmetry_offset=-p.get("asymmetry_offset", 0.0))
    if p.get("asymmetry_offset"):
        p_right["eye_openness"] = openness * (1.0 + p["asymmetry_offset"])
        p_left["eye_openness"] = openness * (1.0 - p["asymmetry_offset"])
    pe = {"right": p_right, "left": p_left}
    if blink is not None:
        p_left["eye_openness"] = p_left.get("eye_openness", 1.0) * max(0.08, min(1.0, ol))
        p_right["eye_openness"] = p_right.get("eye_openness", 1.0) * max(0.08, min(1.0, orr))

    eyes = []
    for s in (-1, 1):
        ex = s * 17.0
        side = "left" if s < 0 else "right"
        p_side = pe[side] if eye_params else None
        k_side = k_eff * (k_left if s < 0 else k_right) / max(0.08, k)
        if name == "binh_thuong":
            eyes += eye(ex, 0, 27, k_side, t, s, st, params=p_side)
        elif name == "vui":
            eyes.append(S(poly([(ex - 9, 5), (ex, -6), (ex + 9, 5)], closed=False), w=4.6))
        elif name == "nhac_nho":
            eyes += eye(ex, 0, 29, k_side, t, s, st, wbar=8, params=p_side)
        elif name == "lo_lang":
            jx = math.sin(t * 28) * 0.4
            eyes += eye(ex + jx, 3, 22, k, t, s, st)
            xi, xo = ex - s * 9, ex + s * 9
            eyes.append(S(poly([(xo + jx, -15), (xi + jx, -21)], closed=False), w=3.2))
        elif name == "buon_ngu":
            eyes.append(
                S(
                    poly(ellipse_pts(ex, -1, 9.5, 8.5 * (0.35 + 0.65 * k), 0, math.pi)),
                    fill=True,
                )
            )
        elif name == "dong_cam":
            eyes.append(S([("M", ex - 9, 4), ("Q", ex, -10, ex + 9, 4)], w=4.2))
            eyes.append(S(circle(ex * 1.45, 15, 5.0), fill=True, color="#FF6B8B", alpha=0.35))
        elif name == "dang_nghi":
            eyes += eye(ex + 5, -5, 25, k_side, t, s, st, params=p_side)
        elif name == "tim":
            pulse = 1.0 + 0.09 * math.sin(t * 8)
            eyes.append(S(heart(ex, 0, 19 * pulse), fill=True))
            if st != "phang":
                eyes.append(
                    S(
                        oval(ex - 3.6, -3.4, 1.7, 2.3),
                        fill=True,
                        color=WHITE,
                        alpha=0.85,
                        halo=False,
                    )
                )
        elif name == "sao":
            pulse = 1.0 + 0.16 * math.sin(t * 6 + s)
            eyes.append(S(star4(ex, 0, 14 * pulse), fill=True))
        elif name == "xoay":
            eyes.append(S(spiral(ex, 0, 11, 2.3, t * 7 * (-s)), w=2.6))
        elif name == "gian":
            xo, xi = ex + s * 10, ex - s * 10
            eyes.append(
                S(
                    [("M", xo, -9), ("L", xi, -1), ("Q", xi, 10, ex, 10),
                     ("Q", xo, 10, xo, -9), ("Z",)],
                    fill=True,
                )
            )
        elif name == "khoc":
            eyes.append(S(bar(ex, 0, 15, 5.5), fill=True))
            phase = (t * 0.9 + (0.0 if s < 0 else 0.5)) % 1.0
            eyes.append(S(drop(ex + s * 4, 7 + phase * 14, 2.6), fill=True, alpha=1.0 - phase))
        elif name == "ngac_nhien":
            if st == "phang":
                eyes.append(S(circle(ex, 0, 8.5 * (0.6 + 0.4 * k)), fill=True))
            else:
                eyes += eye(ex, 0, 17, 0.6 + 0.4 * k, t, s, st)
        elif name == "nheo":
            xb, xt = ex + s * 8, ex - s * 7
            eyes.append(S(poly([(xb, -9), (xt, 0), (xb, 9)], closed=False), w=4.6))
        elif name == "nhay_mat":
            if s < 0:
                eyes.append(S(bar(ex, 0, 7.5, 27 * k), fill=True))
            else:
                eyes.append(S([("M", ex - 8, 3), ("Q", ex, -9, ex + 8, 3)], w=4.2))
        elif name == "ngai":
            eyes += eye(ex + 3, 2, 19, k_side, t, s, st, wbar=6.5, params=p_side)
            eyes.append(S(circle(ex * 1.45, 14, 5.0), fill=True, color="#FF6B8B", alpha=0.4))
        elif name == "ngu":
            eyes.append(S([("M", ex - 9, -2), ("Q", ex, 9, ex + 9, -2)], w=3.8))
        elif name == "le_luoi":
            eyes.append(S(circle(ex + 2, -2, 5.5 * (0.5 + 0.5 * k)), fill=True))
        elif name == "buon":
            xo, xi = ex + s * 9, ex - s * 9
            eyes.append(S(poly([(xo, 3), (xi, -3)], closed=False), w=4.2))
        elif name == "met_moi":
            eyes.append(S(bar(ex, 3, 15, 5.0 * (0.5 + 0.5 * k)), fill=True))
            eyes.append(S([("M", ex - 7, 11), ("Q", ex, 14, ex + 7, 11)], w=1.6, alpha=0.6))
        elif name == "tu_tin":
            eyes.append(S(bar(ex, 1, 15, 5.0 * (0.5 + 0.5 * k)), fill=True))
            y1, y2 = (-9, -7) if s < 0 else (-9, -14)
            eyes.append(S(poly([(ex - 7, y1), (ex + 7, y2)], closed=False), w=2.6))
        elif name == "quan_tam":
            eyes += eye(ex, 2, 23, k_side, t, s, st, params=p_side)
            xi, xo = ex - s * 8, ex + s * 8
            eyes.append(S(poly([(xo, -12), (xi, -17)], closed=False), w=2.4, alpha=0.9))
            eyes.append(S(circle(ex * 1.45, 13, 4.6), fill=True, color="#FF9DB8", alpha=0.28))
        elif name == "tinh_nghich":
            if s < 0:
                eyes.append(S(poly([(ex - 8, -2), (ex, 6), (ex + 8, -2)], closed=False), w=4.4))
            else:
                eyes += eye(ex, 0, 25, k_side, t, s, st, params=p_side)
            y1 = -13
            y2 = -11 if s < 0 else -16
            eyes.append(S(poly([(ex - 7, y1), (ex + 7, y2)], closed=False), w=2.2, alpha=0.85))
        elif name == "hao_hung":
            eyes += eye(ex, -1, 26, min(1.0, k_side * 1.05), t, s, st, params=p_side)
            if st != "phang":
                tw = 0.5 + 0.5 * math.sin(t * 8 + s)
                r = (1.6 + 1.2 * tw) * (1.0 if st != "lap_lanh" else 1.4)
                eyes.append(S(star4(ex + s * 5, -5, r), fill=True, color=WHITE, alpha=0.9, halo=False))
        elif name == "to_mo":
            eyes += eye(ex, -1, 24, k_side, t, s, st, params=p_side)
            y1, y2 = (-12, -15) if s < 0 else (-12, -9)
            eyes.append(S(poly([(ex - 7, y1), (ex + 7, y2)], closed=False), w=2.2, alpha=0.85))
        elif name == "lang_nghe":
            eyes += eye(ex, 0, 24, k_side, t, s, st, params=p_side)
            eyes.append(S(poly([(ex - 7, -12), (ex + 7, -12)], closed=False), w=2.0, alpha=0.7))
        elif name == "binh":
            eyes += eye(ex, 1, 25, k_side, t, s, st, params=p_side)
        elif name == "cuoi_tinh_nghich":
            eyes.append(S(poly([(ex - 9, 4), (ex, -5), (ex + 9, 4)], closed=False), w=4.4))
            y1, y2 = (-12, -14) if s < 0 else (-11, -16)
            eyes.append(S(poly([(ex - 7, y1), (ex + 7, y2)], closed=False), w=2.2, alpha=0.85))
        elif name == "doi_may":
            eyes += eye(ex, -1, 26, k_side, t, s, st, params=p_side)
            y1, y2 = (-13, -11) if s < 0 else (-11, -18)
            eyes.append(S(poly([(ex - 8, y1), (ex + 8, y2)], closed=False), w=2.6, alpha=0.92))
        elif name == "dac_y":
            eyes += eye(ex, 0, 22, k_side, t, s, st, params=p_side)
            y1, y2 = (-11, -15) if s < 0 else (-15, -11)
            eyes.append(S(poly([(ex - 8, y1), (ex + 8, y2)], closed=False), w=2.4, alpha=0.9))
            if st != "phang":
                eyes.append(S(star4(ex + s * 6, -6, 1.8), fill=True, color=WHITE, alpha=0.85, halo=False))
        elif name == "hoai_nghi":
            eyes += eye(ex, 1, 18, k_side, t, s, st, params=p_side)
            y1, y2 = (-10, -10) if s < 0 else (-10, -16)
            eyes.append(S(poly([(ex - 8, y1), (ex + 8, y2)], closed=False), w=2.5, alpha=0.9))
        elif name == "kien_quyet":
            eyes += eye(ex, 0, 24, k_side, t, s, st, params=p_side)
            xo, xi = ex + s * 9, ex - s * 9
            eyes.append(S(poly([(xo, -16), (xi, -11)], closed=False), w=3.0, alpha=0.95))
        elif name == "gian_doi":
            eyes += eye(ex, 1, 20, k_side, t, s, st, params=p_side)
            xo, xi = ex + s * 8, ex - s * 8
            eyes.append(S(poly([(xo, -13), (xi, -10)], closed=False), w=2.3, alpha=0.85))
            eyes.append(S(circle(ex * 1.45, 13, 4.4), fill=True, color="#FF8FB1", alpha=0.35))

    out = [dict(sh, ops=shift(sh["ops"], 0, EYE_DY)) for sh in eyes]

    if name == "nhac_nho":
        a = 0.55 + 0.45 * math.sin(t * 6)
        out.append(S(bar(37, -19, 3.6, 10), fill=True, alpha=a))
        out.append(S(circle(37, -8, 2.2), fill=True, alpha=a))
    elif name in ("lo_lang", "ngai"):
        out.append(S(drop(40, -9, 3.4), fill=True, alpha=0.9))
    elif name == "buon_ngu":
        out += zzz(t)
    elif name == "ngu":
        out += [dict(z, ops=shift(z["ops"], 5, -3)) for z in zzz(t)]
    elif name == "buon":
        phase = (t * 0.6) % 1.0
        out.append(S(drop(-22, 4 + phase * 14, 2.6), fill=True, alpha=1.0 - phase))
    elif name == "dang_nghi":
        for i, x in enumerate((-8, 0, 8)):
            a = 0.25 + 0.75 * max(0.0, math.sin(t * 5 - i * 1.0))
            out.append(S(circle(x, 22, 2.3), fill=True, alpha=a))
    elif name == "tinh_nghich":
        out.append(S(oval(4, MOUTH_Y + 3.5, 3.6, 2.6), fill=True, color="#FF6B8B"))

    if name == "dang_nghi" and not speaking:
        mouth = []
    elif speaking:
        mouth = m_talk(t, mood=name, mouth_open=mouth_open)
    else:
        mouth = {
            "binh_thuong": lambda: m_smile(10, 2.5),
            "vui": lambda: m_open(20, 9),
            "nhac_nho": lambda: m_flat(8),
            "lo_lang": lambda: m_wavy(14, 1.8, t),
            "buon_ngu": lambda: m_o(
                3.5 + 1.2 * math.sin(t * 1.5), 3.5 + 2.0 * math.sin(t * 1.5)
            ),
            "dong_cam": lambda: m_smile(12, 3.5),
            "tim": lambda: m_cat(14, 3.5),
            "sao": lambda: m_open(14, 6),
            "xoay": lambda: m_wavy(14, 2.2, t),
            "gian": lambda: m_smile(12, -3.5),
            "khoc": lambda: m_smile(12, -3.0 + 0.5 * math.sin(t * 20)),
            "ngac_nhien": lambda: m_o(4.0, 5.2),
            "nheo": lambda: m_open(26, 11),
            "nhay_mat": lambda: m_smile(14, 4.5),
            "ngai": lambda: m_wavy(10, 1.2, t * 0.6),
            "ngu": lambda: m_o(3.0, 2.0 + 1.5 * math.sin(t * 1.6)),
            "le_luoi": lambda: m_open(16, 7, tongue=True),
            "buon": lambda: m_smile(12, -3.2),
            "met_moi": lambda: m_wavy(12, 1.0, t * 0.5),
            "tu_tin": lambda: m_smirk(),
            "quan_tam": lambda: m_smile(11, 2.8),
            "tinh_nghich": lambda: m_smirk(),
            "hao_hung": lambda: m_open(22, 10),
            "to_mo": lambda: m_o(3.6, 3.0 + 1.2 * math.sin(t * 1.8)),
            "lang_nghe": lambda: m_flat(9),
            "binh": lambda: m_smile(9, 2.0),
            "cuoi_tinh_nghich": lambda: m_smirk(),
            "doi_may": lambda: m_smirk(),
            "dac_y": lambda: m_smirk(),
            "hoai_nghi": lambda: m_flat(10),
            "kien_quyet": lambda: m_flat(11),
            "gian_doi": lambda: m_o(3.2, 2.4),
        }[name]()
    return out + mouth


def flatten(ops, n=8):
    """Đổi lệnh vẽ thành danh sách điểm (dùng cho bản xem trước và kiểm thử)."""
    pts, cur = [], (0, 0)
    for op in ops:
        if op[0] in ("M", "L"):
            cur = (op[1], op[2])
            pts.append(cur)
        elif op[0] == "Q":
            c, e = (op[1], op[2]), (op[3], op[4])
            for i in range(1, n + 1):
                u = i / n
                pts.append(
                    (
                        (1 - u) ** 2 * cur[0] + 2 * (1 - u) * u * c[0] + u * u * e[0],
                        (1 - u) ** 2 * cur[1] + 2 * (1 - u) * u * c[1] + u * u * e[1],
                    )
                )
            cur = e
    return pts


ACTIONS = {
    "nhay_mat": dict(expr="nhay_mat", dur=1.0, w=3.0, mirror=True, calm=True),
    "cuoi": dict(expr="vui", dur=2.2, w=3.0, bounce=(3.0, 2)),
    "nhun_nhay": dict(expr="vui", dur=1.8, w=2.0, bounce=(4.0, 3), wiggle=3.0),
    "cuoi_to": dict(expr="nheo", dur=1.5, w=1.5, wiggle=4.0),
    "tha_tim": dict(expr="tim", dur=2.0, w=1.5, bounce=(2.5, 2)),
    "lap_lanh": dict(expr="sao", dur=1.8, w=1.5),
    "le_luoi": dict(expr="le_luoi", dur=1.3, w=1.5, tilt=5.0, mirror=True),
    "tu_tin": dict(expr="tu_tin", dur=1.6, w=1.0),
    "nghieng_dau": dict(expr="binh_thuong", dur=2.2, w=2.5, tilt=6.0, calm=True),
    "nhin_quanh": dict(
        expr="binh_thuong",
        dur=3.0,
        w=3.0,
        calm=True,
        gaze=[(-5, 0), (5, 0), (0, -2), (0, 0)],
    ),
    "chop_doi": dict(expr="binh_thuong", dur=0.8, w=2.0, blinks=2, calm=True),
    "ngap": dict(expr="buon_ngu", dur=2.8, w=3.0, calm=True, evening=True),
    "wake_up": dict(expr="hao_hung", dur=0.9, w=0.0, bounce=(3.5, 1), blinks=1, calm=True),
    "celebrate": dict(expr="hao_hung", dur=1.8, w=0.0, bounce=(4.0, 2), wiggle=3.0),
    "think": dict(expr="dang_nghi", dur=1.6, w=0.0, gaze=[(-4.0, -2.0)], calm=True),
    "listen": dict(expr="lang_nghe", dur=1.2, w=0.0, gaze=[(0.0, 0.0)], calm=True),
    "lam_nung": dict(
        expr="tim", dur=2.1, w=0.0, bounce=(2.2, 2), tilt=4.0,
        gaze=[(2.0, -1.0), (0.0, 0.0)],
    ),
    "nho_nho": dict(
        expr="quan_tam", dur=2.4, w=0.0, tilt=5.0,
        gaze=[(0.0, -1.5), (-3.0, 0.5)],
    ),
    "ngai_ngung": dict(
        expr="ngai", dur=1.8, w=0.0, tilt=4.0,
        gaze=[(3.5, 2.0), (0.0, 0.0)],
    ),
    "cui_ngai": dict(
        expr="ngai", dur=2.0, w=0.0, dip=3.0, tilt=3.5,
        gaze=[(3.5, 2.2), (-2.5, 1.8)], calm=True,
    ),
    "nghieng_to_mo": dict(
        expr="to_mo", dur=2.1, w=0.0, tilt=6.5,
        gaze=[(3.0, -1.0), (-2.0, -0.5), (0.0, 0.0)], calm=True,
    ),
    "vui_mung": dict(
        expr="hao_hung", dur=1.6, w=0.0, bounce=(4.0, 2), wiggle=4.0,
    ),
    "cai_yeu": dict(
        expr="gian_doi", dur=2.2, w=0.0, tilt=6.0, blinks=1,
        gaze=[(3.5, -1.0), (0.0, 0.0)],
    ),
    "bat_loi": dict(
        expr="doi_may", dur=2.1, w=0.0, bounce=(2.5, 1), tilt=5.0, blinks=1,
        gaze=[(0.0, 0.0), (2.5, -1.2)],
    ),
    "phan_bien_logic": dict(
        expr="hoai_nghi", dur=2.4, w=0.0, tilt=4.5,
        gaze=[(-4.0, -1.5), (0.0, 0.0)], calm=True,
    ),
    "phan_bien_quan_tam": dict(
        expr="dong_cam", dur=2.6, w=0.0, tilt=3.5, dip=1.8,
        gaze=[(0.0, 0.8), (0.0, 0.0)], calm=True,
    ),
    "chinh_kien": dict(
        expr="kien_quyet", dur=2.2, w=0.0,
        gaze=[(0.0, 0.0)], calm=True,
    ),
}
NIGHT_START, NIGHT_END = 23, 6
EVENING_START = 21


def is_night(hour):
    return hour >= NIGHT_START or hour < NIGHT_END


def pick_action(rng, hour, last=None):
    """Chọn một hành động theo trọng số, lọc theo giờ, tránh lặp hành động trước."""
    evening = hour >= EVENING_START or hour < NIGHT_END
    pool = []
    for name, a in ACTIONS.items():
        if a["w"] <= 0 or name == last:
            continue
        if a.get("evening") and not evening:
            continue
        if is_night(hour) and not a.get("calm"):
            continue
        pool.append((name, a["w"]))
    total = sum(w for _, w in pool)
    r = rng.random() * total
    for name, w in pool:
        r -= w
        if r <= 0:
            return name
    return pool[-1][0]


def next_delay(rng, hour):
    """Số giây chờ đến hành động tiếp theo (khuya thì thưa hơn)."""
    return rng.uniform(15, 40) if is_night(hour) else rng.uniform(6, 16)


def motion(a, u, t, sign=1):
    """Chuyển động của hành động ``a`` tại tiến độ u (0..1): trả về (dy, góc nghiêng).
    Cả hai đều bằng 0 ở u = 0 và u = 1 nên không bị giật khi vào/ra hành động."""
    env = math.sin(math.pi * u)
    dy, ang = 0.0, 0.0
    if "bounce" in a:
        amp, hops = a["bounce"]
        dy = -amp * abs(math.sin(math.pi * hops * u))
    if "dip" in a:
        dy += a["dip"] * env
    if "tilt" in a:
        ang += a["tilt"] * env
    if "wiggle" in a:
        ang += a["wiggle"] * env * math.sin(t * 14)
    return dy, ang * sign


try:
    from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
    from PySide6.QtGui import (
        QColor,
        QCursor,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
    )
    from PySide6.QtWidgets import QApplication, QMenu, QWidget

    HAVE_QT = True
except ImportError:  # pragma: no cover - chỉ chạy khi máy chưa cài PySide6
    HAVE_QT = False


if HAVE_QT:
    FPS = 30

    _NO_PEN = Qt.PenStyle.NoPen
    _SOLID_LINE = Qt.PenStyle.SolidLine
    _ROUND_CAP = Qt.PenCapStyle.RoundCap
    _ROUND_JOIN = Qt.PenJoinStyle.RoundJoin
    _NO_BRUSH = Qt.BrushStyle.NoBrush
    _TRANSPARENT = Qt.GlobalColor.transparent
    _ANTIALIASING = QPainter.RenderHint.Antialiasing
    _ALIGN_STATUS = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    _TIME_ANIMATED_EXPRESSIONS = frozenset(
        {"xoay", "sao", "khoc", "ngu", "buon_ngu", "dang_nghi"}
    )
    _HEX_COLOR_CACHE: dict[str, QColor] = {}

    def _cached_qcolor(hex_str: str) -> QColor:
        col = _HEX_COLOR_CACHE.get(hex_str)
        if col is None:
            col = QColor(hex_str)
            if len(_HEX_COLOR_CACHE) > 128:
                _HEX_COLOR_CACHE.clear()
            _HEX_COLOR_CACHE[hex_str] = col
        return col

    def _ops_cache_key(ops) -> tuple:
        """Tạo khóa hashable cho danh sách lệnh hình học (lượng tử 0.01 đơn vị ảo ~ 0.026px)."""
        key = []
        for op in ops:
            tag = op[0]
            if tag == "M" or tag == "L":
                key.append((tag, round(op[1], 2), round(op[2], 2)))
            elif tag == "Q":
                key.append(
                    (tag, round(op[1], 2), round(op[2], 2), round(op[3], 2), round(op[4], 2))
                )
            else:
                key.append((tag,))
        return tuple(key)

    def to_qpath(ops):
        path = QPainterPath()
        for op in ops:
            if op[0] == "M":
                path.moveTo(op[1], op[2])
            elif op[0] == "L":
                path.lineTo(op[1], op[2])
            elif op[0] == "Q":
                path.quadTo(op[1], op[2], op[3], op[4])
            elif op[0] == "Z":
                path.closeSubpath()
        return path

    _WHITE = QColor("#FFFFFF")
    _BLACK = QColor("#000000")

    def lerp_color(a, b, u):
        if a == b:
            return a
        return QColor(
            int(a.red() + (b.red() - a.red()) * u),
            int(a.green() + (b.green() - a.green()) * u),
            int(a.blue() + (b.blue() - a.blue()) * u),
        )

    def shade(col, f):
        """``f > 0``: pha trắng, ``f < 0``: pha đen."""
        return lerp_color(col, _WHITE if f > 0 else _BLACK, abs(f))

    class FaceCanvas(QWidget):
        """Widget chỉ vẽ khuôn mặt neon.

        Tự chạy hoạt ảnh (chớp mắt, liếc mắt, hành động ngẫu nhiên) bằng QTimer.
        Không tạo cửa sổ, không thoát ứng dụng, không xử lý phím tắt.
        """

        chat_requested = Signal()
        control_requested = Signal()
        menu_requested = Signal(QPoint)

        W = 300
        FACE_H = 192
        PROXIMITY_ENTER_RATIO = 0.75
        PROXIMITY_EXIT_RATIO = 0.90

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setMouseTracking(True)

            self._eye_style = EYE_STYLE
            self._name = DEFAULT
            self._prev_name = DEFAULT
            self._transition_p = 1.0
            self._base = DEFAULT
            self._intensity = 0.6
            self._expr_priority = PRIORITY_AMBIENT
            self._expr_priority_until = 0.0
            self._speaking = False
            self._lip_sync_enabled = True
            self._mouth_open = 0.0
            self._mouth_target = 0.0
            self._mouth_audio_active = False
            self._eye_tracking_enabled = True
            self._cursor_poll_div = 0
            self._last_cursor_global = None
            self._last_face_top_left = None
            self._cursor_in_proximity = False
            self._rng = random.Random()
            self._idle_on = True
            self._action = None
            self._last_action = None
            self._next_action = 5.0
            self._mirror = False
            self._sign = 1
            self._dy = 0.0
            self._ang = 0.0
            self._queued_blinks = 0
            self._color = QColor(EXPRESSIONS[DEFAULT][1])
            self._target = QColor(self._color)
            self._t = 0.0
            self._next_blink = 2.5
            self._blink_start = None

            self._blink_controller = get_blink_controller()
            self._gaze = [0.0, 0.0]
            self._gaze_goal = [0.0, 0.0]
            self._next_glance = 3.0
            self._drag = None
            self._press_pos = None
            self._drag_moved = False
            self._status = ""
            self._blink_progress = 0.0
            self._blink_eye = "both"
            self._emotion_name = DEFAULT_EMOTION
            self._eye_openness_smooth = 1.0

            self._gaze_controller = get_gaze_controller()

            self.setFixedSize(self.W, self.FACE_H)
            self._bg_pixmap: QPixmap | None = None
            self._bg_size: tuple[int, int] = (0, 0)
            self._border_pixmap: QPixmap | None = None
            self._border_key: tuple[int, int, int, int, int] | None = None
            self._qpath_cache: dict[tuple, QPainterPath] = {}
            self._shapes_cache_key: tuple | None = None
            self._shapes_cache_val: list | None = None
            self._frame_pixmap: QPixmap | None = None
            self._frame_key: tuple | None = None
            self._halo_pen = QPen(_WHITE, 2.0, _SOLID_LINE, _ROUND_CAP, _ROUND_JOIN)
            self._core_pen = QPen(_WHITE, 2.0, _SOLID_LINE, _ROUND_CAP, _ROUND_JOIN)
            self._tmp_color = QColor()
            self._body_rect = QRectF(6, 6, self.W - 12, self.FACE_H - 12)
            self._status_rect = QRectF(20, self.FACE_H - 26, self.W - 40, 18)
            self._status_color = QColor(180, 220, 255, 200)
            self._status_font = None
            self._last_blink_ep = None
            self._eye_params: dict = {}
            self._normal_interval = int(1000 / FPS)
            self._mid_interval = 66
            self._low_interval = 200
            self._idle_mid_after = 15.0
            self._idle_low_after = 60.0
            self._last_interaction_ts = time.monotonic()
            self._current_interval = self._normal_interval
            self._last_gaze_xy = (0.0, 0.0)
            self._low_power = False
            self._deep_idle_static = False
            self._paused = False
            self._stopped = False
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._tick)
            self._timer.start(self._normal_interval)

        def set_intensity(self, value: float) -> None:
            """Đặt cường độ biểu cảm (0.15..1.0) để điều chỉnh biên độ chuyển động."""
            try:
                self._intensity = max(0.15, min(1.0, float(value)))
            except (TypeError, ValueError):
                self._intensity = 0.6

        def intensity(self) -> float:
            return self._intensity

        def _priority_allows(self, priority: int) -> bool:
            if self._t >= self._expr_priority_until:
                self._expr_priority = PRIORITY_AMBIENT
            return priority >= self._expr_priority

        def set_expression(
            self,
            name,
            *,
            intensity: float | None = None,
            priority: int = PRIORITY_CONVERSATION,
            hold_seconds: float = 0.0,
        ):
            """Đặt biểu cảm nền (do code quyết định). Hủy hành động đang chạy.

            Chấp nhận cả tên tiếng Việt (vd ``"vui"``) và tên chuẩn (vd ``"HAPPY"``).
            Tôn trọng mức ưu tiên ``priority`` để animation thấp không ghi đè cao.
            """
            if not self._priority_allows(priority):
                return
            name = resolve_expression(name)
            if intensity is not None:
                self.set_intensity(intensity)
            self._expr_priority = priority
            self._expr_priority_until = (
                self._t + max(0.0, float(hold_seconds)) if hold_seconds > 0 else 0.0
            )
            self._base = name
            self._end_action()
            self._show(name)
            self._gaze_controller.set_emotion(
                EXPRESSION_TO_GAZE.get(name, "IDLE")
            )
            self.note_interaction()

        def react_expression(
            self,
            name,
            *,
            intensity: float | None = None,
            priority: int = PRIORITY_INSTANT,
            hold_seconds: float = 0.0,
        ):
            """Phản xạ nhanh: đổi biểu cảm ngay, không chờ chuyển mềm.

            Dùng cho sự kiện tức thời (người dùng quay lại, gửi tin, được khen).
            """
            if not self._priority_allows(priority):
                return
            name = resolve_expression(name)
            if intensity is not None:
                self.set_intensity(intensity)
            self._expr_priority = priority
            self._expr_priority_until = (
                self._t + max(0.0, float(hold_seconds)) if hold_seconds > 0 else 0.0
            )
            self._action = None
            self._mirror = False
            self._dy = 0.0
            self._ang = 0.0
            self._queued_blinks = 0
            self._base = name
            self._prev_name = name
            self._transition_p = 1.0
            self._name = name
            self._target = QColor(EXPRESSIONS[name][1])
            self._color = QColor(self._target)
            self._gaze_controller.set_emotion(
                EXPRESSION_TO_GAZE.get(name, "IDLE")
            )
            self.note_interaction()
            self._blink_controller.stop()
            self._next_action = self._t + next_delay(
                self._rng, datetime.now().hour
            )
            self.note_interaction()
            self.update()

        def look(self, direction: str, hold: float = 1.5) -> bool:
            """Hướng đồng tử theo một trong các trạng thái chuẩn (LOOK_FORWARD, ...)."""
            key = (direction or "").strip().upper()
            target = PUPIL_DIRECTIONS.get(key)
            if target is None:
                return False
            self.note_interaction()
            self._gaze_controller.look_at(target, hold=hold)
            return True

        def mouth_shape(self) -> str:
            """Tên hình dạng miệng đang hiển thị."""
            return mouth_shape_for(self._name, speaking=self._speaking)

        def expression(self):
            return self._name

        def set_speaking(self, on):
            self._speaking = bool(on)
            if on:
                self.note_interaction()
                self._end_action()
            else:
                self._mouth_target = 0.0
                self._mouth_open = 0.0
                self._mouth_audio_active = False
            self._frame_key = None
            self.update()

        def is_speaking(self):
            return self._speaking

        def set_lip_sync_enabled(self, enabled: bool) -> None:
            self._lip_sync_enabled = bool(enabled)
            if not self._lip_sync_enabled:
                self._mouth_target = 0.0
                self._mouth_open = 0.0
                self._mouth_audio_active = False
                self.update()

        def lip_sync_enabled(self) -> bool:
            return self._lip_sync_enabled

        def set_mouth_open(self, level: float) -> None:
            """Nhận mức mở miệng (0..1) từ bộ phân tích âm thanh TTS."""
            if not self._lip_sync_enabled:
                return
            val = max(0.0, min(1.0, float(level)))
            self._mouth_target = val
            self._mouth_audio_active = True
            if val <= 0.0 and not self._speaking:
                self._mouth_open = 0.0
                self._mouth_audio_active = False

        def mouth_open(self) -> float:
            return self._mouth_open

        def set_eye_tracking_enabled(self, enabled: bool) -> None:
            self._eye_tracking_enabled = bool(enabled)
            if not self._eye_tracking_enabled:
                self._cursor_in_proximity = False
            self._gaze_controller.set_eye_tracking_enabled(self._eye_tracking_enabled)

        def eye_tracking_enabled(self) -> bool:
            return self._eye_tracking_enabled

        def set_interaction_mode(self, mode: str) -> None:
            """Đồng bộ chế độ ánh mắt theo trạng thái tương tác chính."""
            self._gaze_controller.set_interaction_mode(mode)

        def _global_face_rect(self) -> QRect:
            """Hình chữ nhật hiện tại của khuôn mặt trong hệ tọa độ toàn cục Qt."""
            local_rect = self.rect()
            w = max(1, local_rect.width())
            h = max(1, local_rect.height())
            top_left = self.mapToGlobal(local_rect.topLeft())
            return QRect(top_left.x(), top_left.y(), w, h)

        def proximity_radii(self) -> tuple[float, float]:
            """Bán kính vào/ra vùng lân cận tỉ lệ theo kích thước thực của khuôn mặt."""
            rect = self.rect()
            span = math.hypot(max(1, rect.width()), max(1, rect.height()))
            return (
                span * self.PROXIMITY_ENTER_RATIO,
                span * self.PROXIMITY_EXIT_RATIO,
            )

        def _distance_to_face(self, gx: int, gy: int) -> tuple[float, QRect]:
            face_rect = self._global_face_rect()
            nearest_x = max(face_rect.left(), min(gx, face_rect.right()))
            nearest_y = max(face_rect.top(), min(gy, face_rect.bottom()))
            return math.hypot(gx - nearest_x, gy - nearest_y), face_rect

        def is_global_point_near(self, gx: int, gy: int) -> bool:
            """Kiểm tra điểm toàn cục (gx, gy) có nằm trong vùng lân cận nhân vật không."""
            dist, _ = self._distance_to_face(gx, gy)
            enter_r, exit_r = self.proximity_radii()
            limit = exit_r if self._cursor_in_proximity else enter_r
            return dist <= limit

        def is_cursor_in_proximity(self) -> bool:
            return self._cursor_in_proximity

        def track_global_point(self, gx: int, gy: int) -> tuple[float, float]:
            """Hướng ánh mắt theo con trỏ khi ở vùng lân cận (tọa độ toàn cục Qt).

            Nếu con trỏ ở xa, ngừng theo dõi và trả ánh mắt mượt về trạng thái tự nhiên.
            Không lưu hoặc ghi log tọa độ chuột.
            """
            if not self._eye_tracking_enabled:
                self._cursor_in_proximity = False
                return self._gaze_controller.gaze
            dist, face_rect = self._distance_to_face(gx, gy)
            enter_r, exit_r = self.proximity_radii()
            limit = exit_r if self._cursor_in_proximity else enter_r
            if dist > limit:
                if self._cursor_in_proximity:
                    self._cursor_in_proximity = False
                    self._gaze_controller.release_cursor_tracking()
                return self._gaze_controller.gaze

            self._cursor_in_proximity = True
            self.note_interaction()
            center = face_rect.center()
            reach_x = max(face_rect.width() * 0.5 + enter_r, 1.0)
            reach_y = max(face_rect.height() * 0.5 + enter_r, 1.0)
            dx = (gx - center.x()) / reach_x
            dy = (gy - center.y()) / reach_y
            return self._gaze_controller.track_cursor(dx, dy)

        def set_eye_style(self, style):
            if style in EYE_STYLES:
                self._eye_style = style
                self._invalidate_render_caches()
                self.update()

        def eye_style(self):
            return self._eye_style

        def set_idle_actions(self, on):
            self._idle_on = bool(on)
            if not on:
                self._end_action()
            else:
                self._next_action = self._t + next_delay(
                    self._rng, datetime.now().hour
                )

        def idle_actions(self):
            return self._idle_on

        def set_status(self, text):
            text = str(text or "")
            if text != self._status:
                self._status = text
                self._frame_key = None
                self.update()

        def current_color(self):
            return QColor(self._color)

        def trigger_action(self, name=None):
            """Làm một hành động ngay (``None``: chọn ngẫu nhiên theo giờ hiện tại)."""
            if self._speaking:
                return
            hour = datetime.now().hour
            if name not in ACTIONS:
                name = pick_action(self._rng, hour, self._last_action)
            action = ACTIONS[name]
            self._action = (name, action, self._t)
            self._last_action = name
            self._mirror = bool(action.get("mirror")) and self._rng.random() < 0.5
            self._sign = self._rng.choice((-1, 1))
            self._show(action["expr"])
            if action.get("blinks"):
                self._blink_controller.trigger("double")

        def reset_to_idle(self):
            self.set_expression(DEFAULT)

        def stop(self) -> None:
            """Dừng timer và hoạt động ngẫu nhiên (dùng khi thoát)."""
            self._stopped = True
            self._paused = False
            self._timer.stop()
            self._end_action()
            self._name = DEFAULT
            self._base = DEFAULT
            self._speaking = False
            self._mouth_target = 0.0
            self._mouth_open = 0.0
            self._mouth_audio_active = False
            self.update()

        def _apply_interval(self, interval_ms: int) -> None:
            """Cập nhật chu kỳ QTimer duy nhất khi thay đổi (không tạo timer mới)."""
            if interval_ms == self._current_interval:
                return
            self._current_interval = interval_ms
            if self._timer.isActive():
                self._timer.setInterval(interval_ms)

        def note_interaction(self) -> None:
            """Ghi nhận tương tác mới và phục hồi 30 FPS ngay lập tức."""
            self._last_interaction_ts = time.monotonic()
            if not self._paused and not self._stopped and not self._low_power:
                self._apply_interval(self._normal_interval)

        def _invalidate_render_caches(self, *, clear_size_caches: bool = False) -> None:
            """Vô hiệu hóa cache hình học/path/frame khi biểu cảm, kiểu mắt hoặc kích thước đổi."""
            self._qpath_cache.clear()
            self._shapes_cache_key = None
            self._shapes_cache_val = None
            self._frame_key = None
            self._frame_pixmap = None
            if clear_size_caches:
                self._bg_pixmap = None
                self._bg_size = (0, 0)
                self._border_pixmap = None
                self._border_key = None

        def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
            """Cập nhật vùng vẽ và vô hiệu hóa toàn bộ cache pixmap/path khi đổi kích thước."""
            super().resizeEvent(event)
            w = max(1, self.width())
            h = max(1, self.height())
            self._body_rect = QRectF(6, 6, max(1, w - 12), max(1, h - 12))
            self._status_rect = QRectF(20, max(0, h - 26), max(1, w - 40), 18)
            self._invalidate_render_caches(clear_size_caches=True)

        def set_low_power(self, on: bool) -> None:
            """Giảm tần số vẽ khi Berry nghỉ; không tắt hẳn animation."""
            on = bool(on)
            if on == self._low_power:
                return
            self._low_power = on
            if on:
                self._apply_interval(self._low_interval)
            else:
                self._last_interaction_ts = time.monotonic()
                self._apply_interval(self._normal_interval)

        def pause(self) -> None:
            """Tạm dừng vẽ khi cửa sổ bị ẩn (không phá trạng thái)."""
            if self._paused or self._stopped:
                return
            self._paused = True
            self._timer.stop()

        def resume(self) -> None:
            """Tiếp tục vẽ sau khi cửa sổ hiện lại."""
            if self._stopped:
                return
            self._paused = False
            if not self._timer.isActive():
                target = self._low_interval if self._low_power else self._normal_interval
                self._current_interval = target
                self._timer.start(target)

        def is_paused(self) -> bool:
            return self._paused

        def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
            """Tự dừng timer vẽ khi widget bị ẩn để giảm CPU idle về ~0%."""
            self.pause()
            super().hideEvent(event)

        def showEvent(self, event) -> None:  # noqa: N802 - Qt API
            """Tự khôi phục animation khi widget hiển thị trở lại."""
            super().showEvent(event)
            self.resume()

        def _tick(self) -> None:
            dt = (
                (1.0 / FPS)
                if self._current_interval == self._normal_interval
                else (self._current_interval / 1000.0)
            )
            self._t += dt
            self._color = lerp_color(self._color, self._target, 0.25)
            if self._transition_p < 1.0:
                self._transition_p = min(
                    1.0, self._transition_p + dt / max(0.05, TRANSITION_SECONDS)
                )

            if (
                self._eye_tracking_enabled
                and not self._low_power
                and self.isVisible()
                and self._name not in ("ngu", "buon_ngu", "dang_nghi")
            ):
                self._cursor_poll_div = (self._cursor_poll_div + 1) % 3
                if self._cursor_poll_div == 0:
                    try:
                        cpos = QCursor.pos()
                        cur_xy = (cpos.x(), cpos.y())
                        tl = self.mapToGlobal(self.rect().topLeft())
                        cur_tl = (tl.x(), tl.y())
                        if (
                            cur_xy != self._last_cursor_global
                            or cur_tl != self._last_face_top_left
                        ):
                            self._last_cursor_global = cur_xy
                            self._last_face_top_left = cur_tl
                            self.track_global_point(cur_xy[0], cur_xy[1])
                    except Exception:
                        pass

            if self._speaking and self._lip_sync_enabled and self._mouth_audio_active:
                tau = 0.042 if self._mouth_target >= self._mouth_open else 0.088
                alpha = 1.0 - math.exp(-max(0.001, dt) / tau)
                self._mouth_open += (self._mouth_target - self._mouth_open) * alpha
                if self._mouth_open < 0.03 and self._mouth_target <= 0.03:
                    self._mouth_open = 0.0
            elif not self._speaking:
                self._mouth_open = 0.0
                self._mouth_target = 0.0
                self._mouth_audio_active = False

            gc = self._gaze_controller
            gc.set_focused(self._speaking or self._action is not None)
            gc.update(dt)
            gx, gy = gc.gaze
            self._gaze[0] = gx
            self._gaze[1] = gy
            self._gaze_goal[0] = gx
            self._gaze_goal[1] = gy
            ep = gc.emotion_params
            self._eye_openness_smooth += (
                (ep.eye_openness - self._eye_openness_smooth) * 0.15
            )

            bc = self._blink_controller
            if self._name in _CLOSED_EYE_EXPRESSIONS:
                if bc.open_left < 1.0 or bc.open_right < 1.0:
                    bc.stop()
            else:
                if ep is not self._last_blink_ep:
                    self._last_blink_ep = ep
                    bc.set_timing(
                        interval=(min(ep.blink_interval), max(ep.blink_interval)),
                        duration_scale=max(0.5, min(2.5, ep.blink_duration / 0.16)),
                    )
                bc.update(dt)

            amp_scale = 0.65 + 0.55 * self._intensity
            if self._action is None:
                if self._speaking:
                    self._dy = 0.7 * amp_scale * math.sin(self._t * 3.8)
                    self._ang = 1.4 * amp_scale * math.sin(self._t * 1.9)
                else:
                    self._dy *= 0.82
                    self._ang *= 0.82
                    if (
                        self._idle_on
                        and self._base == DEFAULT
                        and self._priority_allows(PRIORITY_AMBIENT)
                        and self._t >= self._next_action
                    ):
                        self.trigger_action()
            else:
                _, action, t0 = self._action
                u = (self._t - t0) / action["dur"]
                if u >= 1.0:
                    self._end_action()
                    self._next_action = self._t + next_delay(
                        self._rng, datetime.now().hour
                    )
                else:
                    raw_dy, raw_ang = motion(action, u, self._t, self._sign)
                    self._dy = raw_dy * amp_scale
                    self._ang = raw_ang * amp_scale
                    if action.get("gaze"):
                        gaze = action["gaze"]
                        g = gaze[min(int(u * len(gaze)), len(gaze) - 1)]
                        self._gaze_controller.look_at(g, hold=0.6)
            self._next_glance = self._t + 999.0

            gaze_moving = (
                abs(gx - self._last_gaze_xy[0]) > 0.04
                or abs(gy - self._last_gaze_xy[1]) > 0.04
            )
            self._last_gaze_xy = (gx, gy)
            blinking = bc.open_left < 0.999 or bc.open_right < 0.999
            animating = (
                self._speaking
                or self._transition_p < 1.0
                or self._action is not None
                or blinking
                or gaze_moving
                or self._color != self._target
                or self._name in _TIME_ANIMATED_EXPRESSIONS
            )
            if animating:
                target_interval = self._normal_interval
            elif self._low_power:
                target_interval = self._low_interval
            else:
                idle_s = time.monotonic() - self._last_interaction_ts
                if idle_s >= self._idle_low_after:
                    target_interval = self._low_interval
                elif idle_s >= self._idle_mid_after:
                    target_interval = self._mid_interval
                else:
                    target_interval = self._normal_interval
            self._apply_interval(target_interval)
            self._deep_idle_static = (
                not animating and target_interval == self._low_interval
            )
            if self._deep_idle_static and self._frame_key is not None:
                cur_key = self._current_static_frame_key()
                if cur_key is not None and cur_key == self._frame_key:
                    return

            self.update()

        def _show(self, name):
            name = resolve_expression(name)
            if name != self._name:
                self._prev_name = self._name
                self._transition_p = 0.0
                self._invalidate_render_caches()
            self._name = name
            self._target = _cached_qcolor(EXPRESSIONS[name][1])

        def _end_action(self):
            self._action = None
            self._mirror = False
            self._dy = 0.0
            self._ang = 0.0
            self._queued_blinks = 0
            self._show(self._base)
            self._blink_controller.stop()
            self._next_action = self._t + next_delay(self._rng, datetime.now().hour)

        def set_emotion(self, name):
            """Đặt cảm xúc ánh mắt (tên preset từ gaze_controller)."""
            self._gaze_controller.set_emotion(name)

        def emotion(self):
            return self._gaze_controller.emotion()

        def trigger_blink(self, blink_type=None):
            """Ra lệnh một kiểu chớp mắt. None = ngẫu nhiên theo trọng số."""
            if blink_type is None:
                blink_type = self._blink_controller._weighted_pick()
            return self._blink_controller.trigger(blink_type)

        def _openness(self):
            """Độ mở mắt trung bình (tương thích) nhân độ mở cảm xúc.
            Chớp mắt từng mắt được xử lý riêng qua tham số blink của build()."""
            return max(0.35, min(1.25, self._eye_openness_smooth))

        def _get_bg_pixmap(self, w: int, h: int) -> QPixmap:
            """Vẽ sẵn nền tối bo góc 1 lần vào QPixmap để không rasterize gradient mỗi frame."""
            if self._bg_pixmap is None or self._bg_size != (w, h):
                pm = QPixmap(w, h)
                pm.fill(_TRANSPARENT)
                p = QPainter(pm)
                p.setRenderHint(_ANTIALIASING)
                gradient = QLinearGradient(0, 0, 0, h)
                gradient.setColorAt(0, QColor("#10131C"))
                gradient.setColorAt(1, QColor("#05060A"))
                p.setBrush(gradient)
                p.setPen(_NO_PEN)
                p.drawRoundedRect(self._body_rect, 38, 38)
                p.end()
                self._bg_pixmap = pm
                self._bg_size = (w, h)
            return self._bg_pixmap

        def _get_border_pixmap(self, w: int, h: int, color: QColor) -> QPixmap:
            """Cache 2 lớp viền neon ở glow=1.0 vào QPixmap; chỉ vẽ lại khi đổi kích thước/màu."""
            key = (w, h, color.red(), color.green(), color.blue())
            if self._border_pixmap is None or self._border_key != key:
                pm = QPixmap(w, h)
                pm.fill(_TRANSPARENT)
                p = QPainter(pm)
                p.setRenderHint(_ANTIALIASING)
                p.setBrush(_NO_BRUSH)
                c = QColor(color.red(), color.green(), color.blue())
                for width, alpha in ((7, 45), (2, 200)):
                    c.setAlpha(alpha)
                    p.setPen(QPen(c, width))
                    p.drawRoundedRect(self._body_rect, 38, 38)
                p.end()
                self._border_pixmap = pm
                self._border_key = key
            return self._border_pixmap

        def _get_cached_qpath(self, ops) -> QPainterPath:
            """Tái sử dụng QPainterPath theo khóa hình học đã lượng tử (giới hạn 256 mục)."""
            key = _ops_cache_key(ops)
            path = self._qpath_cache.get(key)
            if path is None:
                path = to_qpath(ops)
                if len(self._qpath_cache) >= 256:
                    self._qpath_cache.clear()
                self._qpath_cache[key] = path
            return path

        def _render_scene(
            self,
            painter: QPainter,
            w: int,
            h: int,
            glow: float,
            ep,
            blink: tuple[float, float],
            mouth_val: float | None,
            shapes_key: tuple | None,
        ) -> None:
            painter.drawPixmap(0, 0, self._get_bg_pixmap(w, h))
            painter.setOpacity(glow)
            painter.drawPixmap(0, 0, self._get_border_pixmap(w, h, self._color))
            painter.setOpacity(1.0)

            scale = min(w / 100.0, h / 64.0) * 0.86
            painter.save()
            painter.translate(
                w / 2 + self._gaze[0] * scale * 0.5,
                h / 2 + (self._gaze[1] * 0.5 + self._dy) * scale,
            )
            painter.rotate(self._ang)
            painter.scale(-scale if self._mirror else scale, scale)
            eye_params = self._eye_params
            eye_params["gaze"] = (self._gaze[0] * 0.55, self._gaze[1] * 0.75)
            eye_params["pupil_scale"] = ep.pupil_scale
            eye_params["eyelid_top"] = ep.eyelid_top
            eye_params["eyelid_bottom"] = ep.eyelid_bottom
            eye_params["eyelid_tilt"] = ep.eyelid_tilt
            eye_params["eye_openness"] = self._eye_openness_smooth
            eye_params["asymmetry_offset"] = ep.asymmetry * math.sin(self._t * 0.7)

            if 0.0 < self._transition_p < 1.0 and self._prev_name != self._name:
                u = self._transition_p * self._transition_p * (3.0 - 2.0 * self._transition_p)
                prev_shapes = build(
                    self._prev_name, self._t, self._openness(), self._speaking,
                    self._eye_style, eye_params=eye_params, blink=blink,
                    mouth_open=mouth_val,
                )
                curr_shapes = build(
                    self._name, self._t, self._openness(), self._speaking,
                    self._eye_style, eye_params=eye_params, blink=blink,
                    mouth_open=mouth_val,
                )
                self._draw_shapes(painter, prev_shapes, glow, opacity=1.0 - u)
                self._draw_shapes(painter, curr_shapes, glow, opacity=u)
            else:
                if (
                    shapes_key is not None
                    and shapes_key == self._shapes_cache_key
                    and self._shapes_cache_val is not None
                ):
                    curr_shapes = self._shapes_cache_val
                else:
                    curr_shapes = build(
                        self._name, self._t, self._openness(), self._speaking,
                        self._eye_style, eye_params=eye_params, blink=blink,
                        mouth_open=mouth_val,
                    )
                    if shapes_key is not None:
                        self._shapes_cache_key = shapes_key
                        self._shapes_cache_val = curr_shapes
                self._draw_shapes(painter, curr_shapes, glow, opacity=1.0)
            painter.restore()

            if self._status:
                if self._status_font is None:
                    f = painter.font()
                    f.setPointSize(8)
                    self._status_font = f
                painter.setPen(self._status_color)
                painter.setFont(self._status_font)
                painter.drawText(self._status_rect, _ALIGN_STATUS, self._status)

        def _current_static_frame_key(self) -> tuple | None:
            """Tính khóa khung hình tĩnh hiện tại (dùng chung cho _tick và paintEvent)."""
            in_transition = 0.0 < self._transition_p < 1.0 and self._prev_name != self._name
            is_time_anim = self._speaking or self._name in _TIME_ANIMATED_EXPRESSIONS
            if in_transition or is_time_anim:
                return None
            w = max(1, self.width())
            h = max(1, self.height())
            glow = (
                0.90
                if self._deep_idle_static
                else (0.85 + 0.15 * math.sin(self._t * 1.3))
            )
            ep = self._gaze_controller.emotion_params
            blink = (self._blink_controller.open_left, self._blink_controller.open_right)
            mouth_val = (
                self._mouth_open
                if (self._speaking and self._lip_sync_enabled and self._mouth_audio_active)
                else None
            )
            asym = (
                0.0
                if self._deep_idle_static
                else (ep.asymmetry * math.sin(self._t * 0.7))
            )
            shapes_key = (
                self._name,
                self._eye_style,
                round(self._eye_openness_smooth, 2),
                round(blink[0], 2),
                round(blink[1], 2),
                round(self._gaze[0], 2),
                round(self._gaze[1], 2),
                round(ep.pupil_scale, 2),
                round(ep.eyelid_top, 2),
                round(ep.eyelid_bottom, 2),
                round(ep.eyelid_tilt, 2),
                round(asym, 2),
                None if mouth_val is None else round(mouth_val, 2),
            )
            return (
                w,
                h,
                shapes_key,
                self._color.red(),
                self._color.green(),
                self._color.blue(),
                round(glow * 40),
                round(self._dy, 2),
                round(self._ang, 2),
                self._mirror,
                self._status,
            )

        def paintEvent(self, _):
            w = max(1, self.width())
            h = max(1, self.height())
            glow = (
                0.90
                if self._deep_idle_static
                else (0.85 + 0.15 * math.sin(self._t * 1.3))
            )
            ep = self._gaze_controller.emotion_params
            blink = (self._blink_controller.open_left, self._blink_controller.open_right)
            mouth_val = (
                self._mouth_open
                if (self._speaking and self._lip_sync_enabled and self._mouth_audio_active)
                else None
            )
            asym = (
                0.0
                if self._deep_idle_static
                else (ep.asymmetry * math.sin(self._t * 0.7))
            )
            in_transition = 0.0 < self._transition_p < 1.0 and self._prev_name != self._name
            is_time_anim = self._speaking or self._name in _TIME_ANIMATED_EXPRESSIONS

            shapes_key: tuple | None = None
            if not in_transition and not is_time_anim:
                shapes_key = (
                    self._name,
                    self._eye_style,
                    round(self._eye_openness_smooth, 2),
                    round(blink[0], 2),
                    round(blink[1], 2),
                    round(self._gaze[0], 2),
                    round(self._gaze[1], 2),
                    round(ep.pupil_scale, 2),
                    round(ep.eyelid_top, 2),
                    round(ep.eyelid_bottom, 2),
                    round(ep.eyelid_tilt, 2),
                    round(asym, 2),
                    None if mouth_val is None else round(mouth_val, 2),
                )

            frame_key: tuple | None = None
            if shapes_key is not None:
                frame_key = (
                    w,
                    h,
                    shapes_key,
                    self._color.red(),
                    self._color.green(),
                    self._color.blue(),
                    round(glow * 40),
                    round(self._dy, 2),
                    round(self._ang, 2),
                    self._mirror,
                    self._status,
                )

            painter = QPainter(self)
            if (
                frame_key is not None
                and frame_key == self._frame_key
                and self._frame_pixmap is not None
            ):
                painter.drawPixmap(0, 0, self._frame_pixmap)
                painter.end()
                return

            if frame_key is not None:
                pm = self._frame_pixmap
                if pm is None or pm.width() != w or pm.height() != h:
                    pm = QPixmap(w, h)
                pm.fill(_TRANSPARENT)
                buf_painter = QPainter(pm)
                buf_painter.setRenderHint(_ANTIALIASING)
                self._render_scene(buf_painter, w, h, glow, ep, blink, mouth_val, shapes_key)
                buf_painter.end()
                self._frame_pixmap = pm
                self._frame_key = frame_key
                painter.drawPixmap(0, 0, pm)
                painter.end()
                return

            painter.setRenderHint(_ANTIALIASING)
            self._render_scene(painter, w, h, glow, ep, blink, mouth_val, None)
            painter.end()

        def _draw_shapes(self, painter, shapes, glow: float, opacity: float = 1.0) -> None:
            base_col = self._color
            halo_pen = self._halo_pen
            core_pen = self._core_pen
            tmp_col = self._tmp_color
            get_qpath = self._get_cached_qpath

            for shape in shapes:
                scol = shape["color"]
                color = _cached_qcolor(scol) if scol else base_col
                r, g, b = color.red(), color.green(), color.blue()
                path = get_qpath(shape["ops"])
                alpha = shape["alpha"] * opacity
                line_width = shape["w"]
                is_fill = shape["fill"]
                if shape["halo"]:
                    tmp_col.setRgb(r, g, b, int(55 * alpha * glow))
                    halo_pen.setColor(tmp_col)
                    halo_pen.setWidthF(3.2 if is_fill else line_width * 2.6)
                    painter.setBrush(_NO_BRUSH)
                    painter.setPen(halo_pen)
                    painter.drawPath(path)
                core_a = int(255 * alpha)
                if is_fill and shape["grad"]:
                    rect = path.boundingRect()
                    grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
                    grad_cfg = shape["grad"]
                    top = shade(color, grad_cfg[0])
                    top.setAlpha(core_a)
                    bottom = shade(color, grad_cfg[1])
                    bottom.setAlpha(core_a)
                    grad.setColorAt(0, top)
                    grad.setColorAt(1, bottom)
                    painter.setBrush(grad)
                    painter.setPen(_NO_PEN)
                elif is_fill:
                    tmp_col.setRgb(r, g, b, core_a)
                    painter.setBrush(tmp_col)
                    painter.setPen(_NO_PEN)
                else:
                    tmp_col.setRgb(r, g, b, core_a)
                    core_pen.setColor(tmp_col)
                    core_pen.setWidthF(line_width)
                    painter.setBrush(_NO_BRUSH)
                    painter.setPen(core_pen)
                painter.drawPath(path)

        def mousePressEvent(self, event):
            self.note_interaction()
            window = self.window()
            window.activateWindow()
            window.setFocus()
            if event.button() == Qt.MouseButton.LeftButton:
                gpos = event.globalPosition().toPoint()
                self._press_pos = gpos
                self._drag_moved = False
                self._drag = gpos - window.frameGeometry().topLeft()

        def mouseMoveEvent(self, event):
            if self._drag is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                gpos = event.globalPosition().toPoint()
                if self._press_pos is not None and (gpos - self._press_pos).manhattanLength() > 6:
                    self._drag_moved = True
                self.window().move(gpos - self._drag)

        def mouseReleaseEvent(self, event):
            was_click = (
                event.button() == Qt.MouseButton.LeftButton
                and self._press_pos is not None
                and not self._drag_moved
            )
            self._drag = None
            self._press_pos = None
            self._drag_moved = False
            window = self.window()
            if hasattr(window, "update_anchor"):
                window.update_anchor()
            if was_click:
                self.control_requested.emit()

        def mouseDoubleClickEvent(self, event):
            event.accept()

        def contextMenuEvent(self, event):
            self.menu_requested.emit(event.globalPos())

    class ScreenFaceWindow(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setWindowTitle("Berry")
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.canvas = FaceCanvas(self)
            self.canvas.menu_requested.connect(self._show_menu)
            self._anchor = QPoint(600, 400)
            self._relayout()

        def _relayout(self):
            self.setFixedSize(FaceCanvas.W, FaceCanvas.FACE_H)
            screen = self.screen().availableGeometry() if self.screen() else None
            top = self._anchor.y()
            if screen is not None:
                top = max(screen.top(), top)
            self.move(self._anchor.x(), top)
            self.canvas.move(0, 0)

        def update_anchor(self):
            self._anchor = self.pos()

        def _show_menu(self, pos):
            menu = QMenu(self)
            for i, name in enumerate(ORDER):
                action = menu.addAction(f"[{KEYS[i]}] {EXPRESSIONS[name][0]}")
                action.triggered.connect(
                    lambda _=False, n=name: self.canvas.set_expression(n)
                )
            menu.addSeparator()
            eye_menu = menu.addMenu("Kiểu mắt")
            for key, label in EYE_STYLES.items():
                eye_menu.addAction(label).triggered.connect(
                    lambda _=False, k=key: self.canvas.set_eye_style(k)
                )
            menu.addAction("Làm thử hành động ngẫu nhiên").triggered.connect(
                lambda: self.canvas.trigger_action()
            )
            menu.addAction("Bật/tắt hành động ngẫu nhiên").triggered.connect(
                lambda: self.canvas.set_idle_actions(not self.canvas.idle_actions())
            )
            menu.addAction("Bật/tắt đang nói").triggered.connect(
                lambda: self.canvas.set_speaking(not self.canvas.is_speaking())
            )
            menu.addAction("Thoát").triggered.connect(QApplication.quit)
            menu.exec(pos)

        def keyPressEvent(self, event):
            key = event.key()
            if key == Qt.Key.Key_Escape:
                QApplication.quit()
                return
            if key == Qt.Key.Key_Space:
                self.canvas.set_speaking(not self.canvas.is_speaking())
                return
            if key == Qt.Key.Key_S:
                names = list(EYE_STYLES)
                index = (names.index(self.canvas.eye_style()) + 1) % len(names)
                self.canvas.set_eye_style(names[index])
                return
            if key == Qt.Key.Key_G:
                self.canvas.trigger_action()
                return
            if key == Qt.Key.Key_H:
                self.canvas.set_idle_actions(not self.canvas.idle_actions())
                return
            text = event.text().upper()
            if text:
                index = KEYS.find(text)
                if 0 <= index < len(ORDER):
                    self.canvas.set_expression(ORDER[index])
                    return
            super().keyPressEvent(event)

    def main():
        app = QApplication(sys.argv)
        face = ScreenFaceWindow()
        screen = app.primaryScreen().availableGeometry()
        face._anchor = QPoint(
            screen.right() - FaceCanvas.W - 24,
            screen.bottom() - FaceCanvas.FACE_H - 24,
        )
        face._relayout()
        face.show()
        face.activateWindow()
        sys.exit(app.exec())


def run_demo() -> None:
    """Mở cửa sổ khuôn mặt độc lập để xem thử 21 biểu cảm."""
    if not HAVE_QT:
        raise SystemExit(
            "Chưa cài PySide6. Chạy: python -m pip install PySide6-Essentials"
        )
    main()


if __name__ == "__main__":
    run_demo()
