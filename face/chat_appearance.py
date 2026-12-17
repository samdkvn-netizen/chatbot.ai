"""Hình nền & hiệu ứng trang trí cho khung trò chuyện Berry.

Module này chỉ phục vụ giao diện hội thoại (không đụng tới AI, giọng nói hay
nhân vật). Thành phần chính:

- ``WALLPAPERS`` / ``WALLPAPER_GROUPS``: thư viện hình nền có sẵn, được vẽ
  bằng ``QPainter`` (không cần Internet, không cần file ảnh đóng gói).
- ``ChatAppearanceStore``: đọc/ghi ``chat_appearance`` trong
  ``data/face_config.json`` và quản lý ảnh cá nhân trong ``data/ui_backgrounds``.
- ``ChatBackgroundCanvas``: QWidget vẽ nền + hạt sáng/cánh hoa phía sau các
  bong bóng chat (nội dung tin nhắn luôn nằm trên lớp trang trí).

Tối ưu: ảnh được render có cache LRU, chỉ chuẩn bị lại khi kích thước/thiết lập
thay đổi, một timer duy nhất cho hiệu ứng và tự dừng khi canvas bị ẩn.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QImageReader,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from core import config as core_config

APPEARANCE_KEY = "chat_appearance"
DEFAULT_BACKGROUND = "flower_sakura"
BACKGROUND_DIR = Path(core_config.DATA) / "ui_backgrounds"
CONFIG_PATH = Path(core_config.CONFIG_PATH)

CUSTOM_PREFIX = "custom:"
SUPPORTED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
MODES = ("fill", "fit", "center")

DEFAULT_APPEARANCE: dict = {
    "background": DEFAULT_BACKGROUND,
    "mode": "fill",
    "blur": 0,
    "brightness": 100,
    "overlay": 28,
    "effects_flowers": True,
    "effects_neon": True,
}


# ---------------------------------------------------------------------------
# Thư viện hình nền dựng sẵn (render bằng QPainter)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wallpaper:
    key: str
    label: str
    group: str


WALLPAPER_GROUPS: tuple[tuple[str, tuple[Wallpaper, ...]], ...] = (
    (
        "🌸 Flower",
        (
            Wallpaper("flower_sakura", "Sakura", "flower"),
            Wallpaper("flower_lavender", "Lavender", "flower"),
            Wallpaper("flower_rose_milk", "Rose Milk", "flower"),
        ),
    ),
    (
        "💜 Neon",
        (
            Wallpaper("neon_purple", "Neon Tím", "neon"),
            Wallpaper("neon_mint", "Neon Mint", "neon"),
        ),
    ),
    (
        "🌌 Dream",
        (
            Wallpaper("dream_stars", "Sao Đêm", "dream"),
            Wallpaper("dream_galaxy", "Ngân Hà", "dream"),
            Wallpaper("dream_sunset", "Hoàng Hôn", "dream"),
        ),
    ),
    (
        "🧸 Cute",
        (
            Wallpaper("cute_clouds", "Mây Bông", "cute"),
            Wallpaper("cute_bubblegum", "Bubblegum", "cute"),
        ),
    ),
    (
        "🌿 Nature",
        (
            Wallpaper("nature_forest", "Rừng Mát", "nature"),
            Wallpaper("nature_ocean", "Biển Xanh", "nature"),
        ),
    ),
)

WALLPAPERS: dict[str, Wallpaper] = {
    item.key: item for _, items in WALLPAPER_GROUPS for item in items
}


def _seed(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def _linear(p: QPainter, w: int, h: int, stops: tuple[tuple[float, str], ...]) -> None:
    grad = QLinearGradient(0.0, 0.0, float(w) * 0.55, float(h))
    for pos, color in stops:
        grad.setColorAt(pos, QColor(color))
    p.fillRect(QRectF(0, 0, w, h), QBrush(grad))


def _blob(p: QPainter, cx: float, cy: float, radius: float, color: str, alpha: int) -> None:
    if radius <= 0:
        return
    grad = QRadialGradient(QPointF(cx, cy), radius)
    inner = QColor(color)
    inner.setAlpha(max(0, min(255, alpha)))
    outer = QColor(color)
    outer.setAlpha(0)
    grad.setColorAt(0.0, inner)
    grad.setColorAt(1.0, outer)
    p.setPen(QPen(Qt.PenStyle.NoPen))
    p.setBrush(QBrush(grad))
    p.drawEllipse(QPointF(cx, cy), radius, radius)


def _petal(
    p: QPainter,
    x: float,
    y: float,
    size: float,
    rotation: float,
    color: str,
    alpha: int,
) -> None:
    p.save()
    p.translate(x, y)
    p.rotate(rotation)
    c = QColor(color)
    c.setAlpha(max(0, min(255, alpha)))
    p.setPen(QPen(Qt.PenStyle.NoPen))
    p.setBrush(QBrush(c))
    p.drawEllipse(QRectF(-size * 0.42, -size * 0.72, size * 0.84, size * 1.32))
    p.restore()


def _flower(
    p: QPainter,
    cx: float,
    cy: float,
    radius: float,
    petal_color: str,
    center_color: str,
    petals: int = 6,
    rotation: float = 0.0,
    alpha: int = 190,
) -> None:
    for i in range(petals):
        p.save()
        p.translate(cx, cy)
        p.rotate(rotation + i * (360.0 / petals))
        c = QColor(petal_color)
        c.setAlpha(max(0, min(255, alpha)))
        p.setPen(QPen(Qt.PenStyle.NoPen))
        p.setBrush(QBrush(c))
        p.drawEllipse(QRectF(-radius * 0.34, -radius, radius * 0.68, radius * 0.94))
        p.restore()
    c = QColor(center_color)
    c.setAlpha(min(255, alpha + 30))
    p.setPen(QPen(Qt.PenStyle.NoPen))
    p.setBrush(QBrush(c))
    p.drawEllipse(QPointF(cx, cy), radius * 0.24, radius * 0.24)


def _stars(p: QPainter, w: int, h: int, rng: random.Random, count: int, alpha: int = 190) -> None:
    for _ in range(count):
        x = rng.uniform(0, w)
        y = rng.uniform(0, h)
        r = rng.choice((0.7, 0.9, 1.2, 1.6, 2.2))
        c = QColor(rng.choice(("#FFFFFF", "#E8E1FF", "#CDEBFF", "#FFE7F3")))
        c.setAlpha(min(255, alpha - rng.randint(0, 90)))
        p.setPen(QPen(Qt.PenStyle.NoPen))
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(x, y), r, r)


def _cloud(p: QPainter, cx: float, cy: float, width: float, color: str, alpha: int) -> None:
    c = QColor(color)
    c.setAlpha(alpha)
    p.setPen(QPen(Qt.PenStyle.NoPen))
    p.setBrush(QBrush(c))
    for dx, dy, scale in (
        (0.0, 0.0, 1.0),
        (-0.34, 0.06, 0.72),
        (0.34, 0.08, 0.68),
        (0.12, -0.18, 0.6),
        (-0.14, -0.14, 0.55),
    ):
        p.drawEllipse(
            QRectF(
                cx + width * dx - width * 0.32 * scale,
                cy + width * dy - width * 0.2 * scale,
                width * 0.64 * scale,
                width * 0.44 * scale,
            )
        )


def _glow_stroke(
    p: QPainter,
    path: QPainterPath,
    color: str,
    width: float,
    alpha: int,
) -> None:
    for factor, a in ((2.4, 0.18), (1.2, 0.38), (0.42, 1.0)):
        c = QColor(color)
        c.setAlpha(max(0, min(255, int(alpha * a))))
        pen = QPen(c)
        pen.setWidthF(max(0.8, width * factor))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        p.drawPath(path)


def _paint_flower_sakura(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#FFF4F8"), (0.4, "#FFE2EE"), (0.72, "#F7E6FF"), (1.0, "#EAF8F3")))
    for _ in range(10):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.12, w * 0.3),
              rng.choice(("#FFC9DE", "#EAD7FF", "#CCF2E3")), 70)
    for _ in range(24):
        _petal(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(10, 26),
               rng.uniform(0, 360), rng.choice(("#F7B9D2", "#F8D3E6", "#FFF0F6")), rng.randint(70, 150))
    for _ in range(8):
        _flower(p, rng.uniform(w * 0.06, w * 0.94), rng.uniform(h * 0.06, h * 0.94),
                rng.uniform(28, 58), "#FFD3E5", "#FFE6A8", 6, rng.uniform(0, 60), 150)


def _paint_flower_lavender(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#F6EFFF"), (0.45, "#EEE2FF"), (0.8, "#E7F8F1"), (1.0, "#FBF7FF")))
    for _ in range(9):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.1, w * 0.28),
              rng.choice(("#D9C6FF", "#C4B5FD", "#BDEBD8")), 60)
    for i in range(14):
        x = w * (0.05 + i * 0.07) + rng.uniform(-14, 14)
        top = h * rng.uniform(0.15, 0.42)
        stem = QPainterPath(QPointF(x, h * 1.02))
        stem.quadTo(x + rng.uniform(-16, 16), h * 0.7, x, top)
        pen = QPen(QColor(140, 176, 150, 90))
        pen.setWidthF(2.0)
        p.setPen(pen)
        p.drawPath(stem)
        for k in range(6):
            cy = top + k * 9.0
            c = QColor(rng.choice(("#B69CFF", "#D3C2FF", "#A78BFA")))
            c.setAlpha(150)
            p.setPen(QPen(Qt.PenStyle.NoPen))
            p.setBrush(QBrush(c))
            p.drawEllipse(QRectF(x - 5.0, cy, 10.0, 6.5))
    for _ in range(6):
        _flower(p, rng.uniform(0, w), rng.uniform(0, h * 0.7), rng.uniform(20, 40),
                "#E4D7FF", "#FFF2C8", 5, rng.uniform(0, 72), 120)


def _paint_flower_rose_milk(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#FFF7F3"), (0.42, "#FFE9F2"), (0.75, "#F2E6FF"), (1.0, "#E9FBF4")))
    for _ in range(12):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.1, w * 0.26),
              rng.choice(("#FFD2E2", "#E7D6FF", "#D6F5E7")), 78)
    for _ in range(5):
        cx = rng.uniform(w * 0.1, w * 0.9)
        cy = rng.uniform(h * 0.1, h * 0.9)
        for step in range(4):
            radius = rng.uniform(40, 66) * (1.0 - step * 0.2)
            _flower(p, cx, cy, radius, rng.choice(("#FFC7DA", "#F5D0E6", "#FFD9E6")),
                    "#FFF3C4", 7, rng.uniform(0, 50), 90 - step * 14)
    for _ in range(20):
        _petal(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, 18),
               rng.uniform(0, 360), rng.choice(("#F6B9CE", "#F9D7E8")), rng.randint(70, 140))


def _paint_neon_purple(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#130E26"), (0.5, "#241645"), (1.0, "#0D1B2C")))
    for _ in range(9):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.1, w * 0.32),
              rng.choice(("#8B5CF6", "#22D3EE", "#EC4899")), 46)
    for i in range(5):
        path = QPainterPath(QPointF(-60, h * (0.2 + i * 0.16)))
        path.cubicTo(w * 0.35, h * (0.05 + i * 0.18), w * 0.6, h * (0.9 - i * 0.14), w + 60, h * (0.3 + i * 0.12))
        _glow_stroke(p, path, "#A78BFA" if i % 2 == 0 else "#5EEAD4", 1.6, 120)
    _stars(p, w, h, rng, 90, 150)


def _paint_neon_mint(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#08161D"), (0.55, "#0F2A31"), (1.0, "#1A103C")))
    for _ in range(10):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.1, w * 0.3),
              rng.choice(("#2DD4BF", "#38BDF8", "#A78BFA")), 44)
    for x in range(-int(w), int(w * 2), 70):
        pen = QPen(QColor(94, 234, 212, 26))
        pen.setWidthF(1.0)
        p.setPen(pen)
        p.drawLine(QPointF(x, 0), QPointF(x + h * 0.6, h))
    for i in range(3):
        path = QPainterPath(QPointF(0, h * (0.55 + i * 0.12)))
        path.cubicTo(w * 0.3, h * (0.4 + i * 0.1), w * 0.7, h * (0.85 - i * 0.08), w, h * (0.5 + i * 0.1))
        _glow_stroke(p, path, "#5EEAD4" if i % 2 == 0 else "#A78BFA", 1.2, 110)
    _stars(p, w, h, rng, 70, 130)


def _paint_dream_stars(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#171235"), (0.55, "#2A1E55"), (1.0, "#0F1B33")))
    for _ in range(8):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.12, w * 0.34),
              rng.choice(("#6D5BD0", "#3E7CB1", "#B48CD9")), 34)
    _stars(p, w, h, rng, 170, 220)
    _blob(p, w * 0.78, h * 0.2, w * 0.09, "#FFF6D8", 120)
    _stars(p, w, h, rng, 24, 255)


def _paint_dream_galaxy(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#14102B"), (0.5, "#1E1340"), (1.0, "#0B1426")))
    for _ in range(18):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.06, w * 0.24),
              rng.choice(("#7C3AED", "#EC4899", "#22D3EE", "#A78BFA")), 40)
    band = QPainterPath(QPointF(-40, h * 0.82))
    band.cubicTo(w * 0.3, h * 0.5, w * 0.65, h * 0.35, w + 40, h * 0.12)
    pen = QPen(QColor(255, 230, 255, 20))
    pen.setWidthF(h * 0.22)
    p.setPen(pen)
    p.drawPath(band)
    _stars(p, w, h, rng, 150, 230)


def _paint_dream_sunset(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#FFE8D6"), (0.35, "#FFC9DA"), (0.68, "#D4B8FF"), (1.0, "#8E7FD8")))
    _blob(p, w * 0.68, h * 0.58, w * 0.22, "#FFF1C9", 170)
    _blob(p, w * 0.68, h * 0.58, w * 0.42, "#FFD6E6", 80)
    for _ in range(9):
        _cloud(p, rng.uniform(0, w), rng.uniform(h * 0.1, h * 0.55), rng.uniform(w * 0.16, w * 0.34),
               "#FFF6FB", rng.randint(60, 120))
    _stars(p, w, h * 0.45, rng, 40, 150)


def _paint_cute_clouds(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#E4F5FF"), (0.45, "#F2ECFF"), (1.0, "#FFF1F6")))
    for _ in range(7):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.12, w * 0.24),
              rng.choice(("#BFE4FF", "#DCCEFF", "#FFD6EA")), 70)
    for _ in range(9):
        _cloud(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.16, w * 0.36),
               "#FFFFFF", rng.randint(110, 190))
    for _ in range(10):
        _petal(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(7, 14),
               rng.uniform(0, 360), "#FFD0E4", rng.randint(90, 160))


def _paint_cute_bubblegum(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#FFE9F4"), (0.5, "#F6E6FF"), (1.0, "#E8F9F4")))
    for _ in range(16):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.05, w * 0.2),
              rng.choice(("#FFC2DE", "#E1C8FF", "#C7F3E3", "#FFE7A8")), 90)
    for _ in range(9):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        radius = rng.uniform(16, 34)
        p.setPen(QPen(QColor(255, 255, 255, 150), 2.0))
        p.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        p.drawEllipse(QPointF(cx, cy), radius, radius)
    for _ in range(12):
        _petal(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(6, 16),
               rng.uniform(0, 360), rng.choice(("#FFB8D8", "#D9C2FF")), rng.randint(80, 150))


def _paint_nature_forest(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#F0FAF1"), (0.5, "#DCF3DF"), (1.0, "#BEE4D2")))
    for _ in range(8):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.14, w * 0.32),
              rng.choice(("#BDE8CB", "#9FD9C4", "#EAF7D9")), 80)
    for _ in range(6):
        x = rng.uniform(0, w)
        ray = QPainterPath(QPointF(x, 0))
        ray.lineTo(x + rng.uniform(60, 150), 0)
        ray.lineTo(x + rng.uniform(180, 320), h)
        ray.lineTo(x + rng.uniform(60, 140), h)
        ray.closeSubpath()
        p.setPen(QPen(Qt.PenStyle.NoPen))
        p.setBrush(QBrush(QColor(255, 255, 240, 34)))
        p.drawPath(ray)
    for _ in range(26):
        x, y = rng.uniform(0, w), rng.uniform(h * 0.25, h)
        size = rng.uniform(18, 52)
        _petal(p, x, y, size, rng.uniform(0, 360), rng.choice(("#7FC8A9", "#A5DCC0", "#68B695")),
               rng.randint(60, 120))


def _paint_nature_ocean(p: QPainter, w: int, h: int, rng: random.Random) -> None:
    _linear(p, w, h, ((0.0, "#E9FAFD"), (0.45, "#CDEFF7"), (1.0, "#BBDDF2")))
    _blob(p, w * 0.5, h * 0.15, w * 0.42, "#FFFFFF", 120)
    for _ in range(8):
        _blob(p, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(w * 0.1, w * 0.26),
              rng.choice(("#A8E4EC", "#C7D9FF", "#CFEFF7")), 70)
    for i in range(6):
        path = QPainterPath(QPointF(-40, h * (0.55 + i * 0.08)))
        path.cubicTo(w * 0.3, h * (0.42 + i * 0.08), w * 0.65, h * (0.75 + i * 0.05), w + 40, h * (0.5 + i * 0.08))
        pen = QPen(QColor(255, 255, 255, 110))
        pen.setWidthF(2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawPath(path)
    _stars(p, w, h * 0.35, rng, 26, 120)


_PAINTERS = {
    "flower_sakura": _paint_flower_sakura,
    "flower_lavender": _paint_flower_lavender,
    "flower_rose_milk": _paint_flower_rose_milk,
    "neon_purple": _paint_neon_purple,
    "neon_mint": _paint_neon_mint,
    "dream_stars": _paint_dream_stars,
    "dream_galaxy": _paint_dream_galaxy,
    "dream_sunset": _paint_dream_sunset,
    "cute_clouds": _paint_cute_clouds,
    "cute_bubblegum": _paint_cute_bubblegum,
    "nature_forest": _paint_nature_forest,
    "nature_ocean": _paint_nature_ocean,
}


@lru_cache(maxsize=6)
def render_wallpaper(key: str, width: int = 1280, height: int = 800) -> QImage:
    """Render (hoặc lấy từ cache) một hình nền có sẵn."""
    width = max(120, int(width))
    height = max(80, int(height))
    image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("#FBF7FF"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    fn = _PAINTERS.get(key) or _PAINTERS[DEFAULT_BACKGROUND]
    fn(painter, width, height, random.Random(_seed(key)))
    painter.end()
    return image


@lru_cache(maxsize=4)
def _load_custom_image(path_str: str, mtime: float, max_side: int = 1920) -> QImage:
    reader = QImageReader(path_str)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and max(size.width(), size.height()) > max_side:
        scale = max_side / float(max(size.width(), size.height()))
        reader.setScaledSize(
            QSize(max(1, int(size.width() * scale)), max(1, int(size.height() * scale)))
        )
    image = reader.read()
    if image.isNull():
        return QImage()
    if image.format() != QImage.Format.Format_ARGB32_Premultiplied:
        image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    return image


def custom_path(filename: str, assets_dir: Path | str | None = None) -> Path | None:
    """Đường dẫn an toàn tới ảnh cá nhân trong ``data/ui_backgrounds``."""
    name = str(filename or "")
    if name.startswith(CUSTOM_PREFIX):
        name = name[len(CUSTOM_PREFIX):]
    name = name.strip()
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    base_dir = Path(assets_dir) if assets_dir is not None else BACKGROUND_DIR
    return base_dir / name


def background_path(background: str, assets_dir: Path | str | None = None) -> Path | None:
    if not str(background or "").startswith(CUSTOM_PREFIX):
        return None
    return custom_path(background, assets_dir=assets_dir)


def resolve_wallpaper(background: str, assets_dir: Path | str | None = None) -> QImage | None:
    """Ảnh nền đã chọn (QImage) hoặc ``None`` nếu là ảnh cá nhân bị thiếu/lỗi."""
    key = str(background or "").strip()
    if key.startswith(CUSTOM_PREFIX):
        path = custom_path(key, assets_dir=assets_dir)
        if path is None or not path.is_file():
            return None
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        image = _load_custom_image(str(path), mtime)
        return image if not image.isNull() else None
    if key not in WALLPAPERS:
        key = DEFAULT_BACKGROUND
    return render_wallpaper(key, 1280, 800)


def clear_wallpaper_cache() -> None:
    """Giải phóng cache ảnh khi đổi nền nhiều lần hoặc khi đóng ứng dụng."""
    render_wallpaper.cache_clear()
    _load_custom_image.cache_clear()
    _GLOW_CACHE.clear()
    _FLOWER_CACHE.clear()


# ---------------------------------------------------------------------------
# Chuẩn hoá & lưu cài đặt
# ---------------------------------------------------------------------------


def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def normalize_appearance(values: dict | None) -> dict:
    raw = values if isinstance(values, dict) else {}
    background = str(raw.get("background") or DEFAULT_BACKGROUND).strip()
    if not background.startswith(CUSTOM_PREFIX) and background not in WALLPAPERS:
        background = DEFAULT_BACKGROUND
    mode = str(raw.get("mode") or "fill").strip().lower()
    if mode not in MODES:
        mode = "fill"
    return {
        "background": background,
        "mode": mode,
        "blur": _clamp(raw.get("blur", 0), 0, 20, 0),
        "brightness": _clamp(raw.get("brightness", 100), 60, 140, 100),
        "overlay": _clamp(raw.get("overlay", 28), 0, 80, 28),
        "effects_flowers": bool(raw.get("effects_flowers", True)),
        "effects_neon": bool(raw.get("effects_neon", True)),
    }


def _read_json(path: Path) -> dict:
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> bool:
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.ui.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    except OSError:
        return False
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _file_mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0


def _is_readable_image(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        if not reader.canRead():
            return False
        size = reader.size()
        if size.isValid() and max(size.width(), size.height()) > 64:
            reader.setScaledSize(QSize(32, 32))
        return not reader.read().isNull()
    except (OSError, ValueError):
        return False


def _estimate_is_dark(image: QImage) -> bool:
    if image.isNull():
        return False
    tiny = image.scaled(
        16, 16,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )
    total = 0.0
    count = tiny.width() * tiny.height()
    if count <= 0:
        return False
    for y in range(tiny.height()):
        for x in range(tiny.width()):
            c = tiny.pixelColor(x, y)
            total += 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
    return (total / float(count)) < 122.0


class ChatAppearanceStore:
    """Đọc/ghi cài đặt ``chat_appearance`` và quản lý ảnh nền cá nhân."""

    def __init__(self, config_path: Path | str | None = None,
                 assets_dir: Path | str | None = None) -> None:
        self.config_path = Path(config_path) if config_path else CONFIG_PATH
        self.assets_dir = Path(assets_dir) if assets_dir else BACKGROUND_DIR

    def _resolve_custom(self, background: str) -> Path | None:
        name = str(background or "")
        if name.startswith(CUSTOM_PREFIX):
            name = name[len(CUSTOM_PREFIX):]
        name = name.strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            return None
        return self.assets_dir / name

    # -- cài đặt ---------------------------------------------------------
    def load(self) -> tuple[dict, str]:
        raw = _read_json(self.config_path).get(APPEARANCE_KEY)
        values = normalize_appearance(raw)
        notice = ""
        if values["background"].startswith(CUSTOM_PREFIX):
            path = self._resolve_custom(values["background"])
            if path is None or not path.is_file():
                values = normalize_appearance(DEFAULT_APPEARANCE)
                notice = "Ảnh nền cá nhân không còn tồn tại — Berry đã dùng lại nền mặc định."
            elif not _is_readable_image(path):
                values = normalize_appearance(DEFAULT_APPEARANCE)
                notice = "Ảnh nền cá nhân bị lỗi — Berry đã dùng lại nền mặc định."
        return values, notice

    def save(self, values: dict) -> bool:
        merged = _read_json(self.config_path)
        merged[APPEARANCE_KEY] = normalize_appearance(values)
        return _write_json(self.config_path, merged)

    # -- ảnh cá nhân -----------------------------------------------------
    def ensure_assets_dir(self) -> bool:
        try:
            self.assets_dir.mkdir(parents=True, exist_ok=True)
            return True
        except OSError:
            return False

    def import_image(self, source: Path | str) -> str | None:
        """Sao chép ảnh người dùng vào thư mục riêng; trả về key ``custom:<file>``."""
        src = Path(source)
        if not src.is_file() or src.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            return None
        reader = QImageReader(str(src))
        reader.setAutoTransform(True)
        if not reader.canRead() or reader.read().isNull():
            return None
        if not self.ensure_assets_dir():
            return None
        suffix = src.suffix.lower()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"bg_{stamp}_{os.urandom(3).hex()}{suffix}"
        target = self.assets_dir / name
        index = 1
        while target.exists():
            name = f"bg_{stamp}_{os.urandom(3).hex()}_{index}{suffix}"
            target = self.assets_dir / name
            index += 1
        try:
            shutil.copy2(src, target)
        except (OSError, shutil.Error):
            return None
        return f"{CUSTOM_PREFIX}{name}"

    def custom_entries(self) -> list[tuple[str, str, Path]]:
        """Danh sách ``(key, tên hiển thị, path)`` ảnh cá nhân, mới nhất trước."""
        if not self.assets_dir.is_dir():
            return []
        files: list[Path] = []
        try:
            for path in self.assets_dir.iterdir():
                if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
                    files.append(path)
        except OSError:
            return []
        files.sort(key=_file_mtime, reverse=True)
        return [
            (f"{CUSTOM_PREFIX}{path.name}", path.stem, path)
            for path in files
        ]

    def delete_custom(self, background: str) -> bool:
        path = self._resolve_custom(background)
        if path is None:
            return False
        try:
            if path.parent.resolve() != self.assets_dir.resolve():
                return False
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False


# ---------------------------------------------------------------------------
# Lớp trang trí chuyển động (cánh hoa rơi + hạt sáng neon)
# ---------------------------------------------------------------------------


_PETAL_COLORS = ("#FFC4DB", "#F6D3E8", "#D9C6FF", "#FFE3EF", "#CFF3E4")
_NEON_COLORS = ("#A78BFA", "#5EEAD4", "#F0ABFC", "#7DD3FC")
_FLOWER_SPRITE_COLORS = ("#FFD3E5", "#E4D4FF", "#CCF5E7")

_GLOW_CACHE: dict[str, QPixmap] = {}
_FLOWER_CACHE: dict[str, QPixmap] = {}


def _flower_sprite(color: str) -> QPixmap:
    sprite = _FLOWER_CACHE.get(color)
    if sprite is not None:
        return sprite
    size = 64
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx = cy = size / 2.0
    _blob(painter, cx, cy, size * 0.48, "#C4B5FD", 75)
    _flower(painter, cx, cy, size * 0.28, color, "#FFF4C4", petals=5, rotation=18.0, alpha=205)
    painter.end()
    sprite = QPixmap.fromImage(image)
    _FLOWER_CACHE[color] = sprite
    return sprite


def _glow_sprite(color: str) -> QPixmap:
    sprite = _GLOW_CACHE.get(color)
    if sprite is not None:
        return sprite
    size = 96
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    grad = QRadialGradient(QPointF(size / 2.0, size / 2.0), size / 2.0)
    core = QColor(color)
    core.setAlpha(220)
    mid = QColor(color)
    mid.setAlpha(70)
    edge = QColor(color)
    edge.setAlpha(0)
    grad.setColorAt(0.0, core)
    grad.setColorAt(0.45, mid)
    grad.setColorAt(1.0, edge)
    painter.setPen(QPen(Qt.PenStyle.NoPen))
    painter.setBrush(QBrush(grad))
    painter.drawEllipse(0, 0, size, size)
    painter.end()
    sprite = QPixmap.fromImage(image)
    _GLOW_CACHE[color] = sprite
    return sprite


class _Drifter:
    __slots__ = ("x", "y", "speed", "size", "rotation", "spin", "sway", "phase", "color", "alpha")

    def __init__(self, rng: random.Random, width: int, height: int, *, initial: bool) -> None:
        self.x = rng.uniform(0, max(1, width))
        self.y = rng.uniform(0, max(1, height)) if initial else -rng.uniform(10, height * 0.4)
        self.speed = rng.uniform(7.0, 20.0)
        self.size = rng.uniform(5.0, 12.0)
        self.rotation = rng.uniform(0, 360)
        self.spin = rng.uniform(-24.0, 24.0)
        self.sway = rng.uniform(6.0, 22.0)
        self.phase = rng.uniform(0, math.tau)
        self.color = rng.choice(_PETAL_COLORS)
        self.alpha = rng.randint(90, 180)


class _GlowDot:
    __slots__ = ("x", "y", "radius", "phase", "speed", "drift", "color")

    def __init__(self, rng: random.Random, width: int, height: int, *, initial: bool) -> None:
        self.x = rng.uniform(0, max(1, width))
        self.y = rng.uniform(0, max(1, height)) if initial else rng.uniform(0, height)
        self.radius = rng.uniform(9.0, 30.0)
        self.phase = rng.uniform(0, math.tau)
        self.speed = rng.uniform(0.4, 1.3)
        self.drift = rng.uniform(-6.0, 6.0)
        self.color = rng.choice(_NEON_COLORS)


class _GlowFlower:
    __slots__ = ("x", "y", "size", "phase", "speed", "color")

    def __init__(self, rng: random.Random, width: int, height: int) -> None:
        # Ưu tiên nằm gần mép để không che nội dung tin nhắn giữa khung chat
        side = rng.choice((0, 1))
        margin_x = rng.uniform(0.03, 0.16) if side == 0 else rng.uniform(0.84, 0.97)
        self.x = max(12.0, min(float(max(24, width)) - 12.0, width * margin_x))
        self.y = rng.uniform(height * 0.08, max(24.0, height * 0.92))
        self.size = rng.uniform(18.0, 30.0)
        self.phase = rng.uniform(0, math.tau)
        self.speed = rng.uniform(0.6, 1.2)
        self.color = rng.choice(_FLOWER_SPRITE_COLORS)


class ParticleField:
    """Tập hạt nhẹ: hoa nhỏ phát sáng, cánh hoa trôi chậm và hạt sáng neon."""

    def __init__(self) -> None:
        self._width = 420
        self._height = 600
        self._flowers = True
        self._neon = True
        self._petals: list[_Drifter] = []
        self._mini_flowers: list[_GlowFlower] = []
        self._dots: list[_GlowDot] = []
        self._rng = random.Random(20261212)
        self._built = False

    def set_bounds(self, width: int, height: int) -> bool:
        width = max(80, int(width))
        height = max(80, int(height))
        if (width, height) == (self._width, self._height):
            return False
        self._width, self._height = width, height
        for petal in self._petals:
            petal.x = min(max(0.0, petal.x), float(width))
            petal.y = min(petal.y, float(height))
        for flw in self._mini_flowers:
            flw.x = min(max(10.0, flw.x), float(width) - 10.0)
            flw.y = min(max(10.0, flw.y), float(height) - 10.0)
        for dot in self._dots:
            dot.x = min(max(0.0, dot.x), float(width))
            dot.y = min(max(0.0, dot.y), float(height))
        return True

    def configure(self, flowers: bool, neon: bool) -> None:
        if not self._built or flowers != self._flowers:
            self._petals = (
                [_Drifter(self._rng, self._width, self._height, initial=True) for _ in range(14)]
                if flowers
                else []
            )
            self._mini_flowers = (
                [_GlowFlower(self._rng, self._width, self._height) for _ in range(5)]
                if flowers
                else []
            )
        if not self._built or neon != self._neon:
            self._dots = (
                [_GlowDot(self._rng, self._width, self._height, initial=True) for _ in range(16)]
                if neon
                else []
            )
        self._flowers, self._neon = flowers, neon
        self._built = True

    @property
    def active(self) -> bool:
        return bool(self._petals or self._mini_flowers or self._dots)

    def advance(self, dt: float) -> None:
        dt = max(0.0, min(0.2, float(dt)))
        width, height = float(self._width), float(self._height)
        for petal in self._petals:
            petal.y += petal.speed * dt
            petal.phase += dt * 0.9
            petal.x += math.sin(petal.phase) * petal.sway * dt
            petal.rotation += petal.spin * dt
            if petal.y - petal.size > height:
                petal.y = -petal.size * 2
                petal.x = self._rng.uniform(0, width)
            if petal.x < -24:
                petal.x = width + 12
            elif petal.x > width + 24:
                petal.x = -12
        for flw in self._mini_flowers:
            flw.phase += dt * flw.speed
        for dot in self._dots:
            dot.phase += dt * dot.speed
            dot.y -= dt * 3.0
            dot.x += math.sin(dot.phase * 0.6) * dot.drift * dt
            if dot.y + dot.radius < 0:
                dot.y = height + dot.radius
                dot.x = self._rng.uniform(0, width)

    def paint(self, painter: QPainter) -> None:
        if not self._petals and not self._mini_flowers and not self._dots:
            return
        painter.save()
        for dot in self._dots:
            pulse = 0.5 + 0.5 * math.sin(dot.phase)
            painter.setOpacity(0.16 + 0.36 * pulse)
            size = int(dot.radius * 2)
            sprite = _glow_sprite(dot.color)
            painter.drawPixmap(
                QRectF(dot.x - dot.radius, dot.y - dot.radius, size, size),
                sprite,
                QRectF(0, 0, sprite.width(), sprite.height()),
            )
        for flw in self._mini_flowers:
            pulse = 0.5 + 0.5 * math.sin(flw.phase)
            painter.setOpacity(0.32 + 0.38 * pulse)
            half = flw.size * (0.46 + 0.08 * pulse)
            dy = math.sin(flw.phase * 0.7) * 3.0
            sprite = _flower_sprite(flw.color)
            painter.drawPixmap(
                QRectF(flw.x - half, flw.y + dy - half, half * 2.0, half * 2.0),
                sprite,
                QRectF(0, 0, sprite.width(), sprite.height()),
            )
        painter.setOpacity(1.0)
        for petal in self._petals:
            _petal(painter, petal.x, petal.y, petal.size, petal.rotation, petal.color, petal.alpha)
        painter.restore()


# ---------------------------------------------------------------------------
# Canvas nền hội thoại
# ---------------------------------------------------------------------------


class ChatBackgroundCanvas(QWidget):
    """Canvas vẽ nền (ảnh + lớp phủ) và hiệu ứng trang trí phía sau bong bóng chat."""

    def __init__(self, parent=None, assets_dir: Path | str | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ChatCanvas")
        self.setAutoFillBackground(False)
        self._corner_radius = 0.0
        self._assets_dir: Path | None = Path(assets_dir) if assets_dir is not None else None

        self._appearance = normalize_appearance(DEFAULT_APPEARANCE)
        self._base_pixmap: QPixmap | None = None
        self._scaled_pixmap: QPixmap | None = None
        self._scaled_offset = QPointF(0.0, 0.0)
        self._scaled_key: tuple[str, str, int, int, int] | None = None
        self._is_dark_bg = False
        self._background_missing = False
        self._particles = ParticleField()
        self._particles.configure(True, True)
        self._last_tick = time.monotonic()

        self._prep_timer = QTimer(self)
        self._prep_timer.setSingleShot(True)
        self._prep_timer.setInterval(45)
        self._prep_timer.timeout.connect(self._prepare_background)

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(45)
        self._tick_timer.timeout.connect(self._on_tick)

    # -- API -------------------------------------------------------------
    def set_assets_dir(self, assets_dir: Path | str | None) -> None:
        self._assets_dir = Path(assets_dir) if assets_dir is not None else None
        self._schedule_prepare()

    def set_corner_radius(self, radius: float) -> None:
        self._corner_radius = max(0.0, float(radius))
        self.update()

    def set_appearance(self, values: dict) -> None:
        self._appearance = normalize_appearance(values)
        self._particles.configure(
            bool(self._appearance["effects_flowers"]),
            bool(self._appearance["effects_neon"]),
        )
        self._schedule_prepare()
        self._sync_animation()

    def background_missing(self) -> bool:
        return self._background_missing

    def is_dark_background(self) -> bool:
        return self._is_dark_bg

    def shutdown(self) -> None:
        self._tick_timer.stop()
        self._prep_timer.stop()
        self._base_pixmap = None
        self._scaled_pixmap = None
        self._scaled_key = None
        clear_wallpaper_cache()

    # -- nội bộ ----------------------------------------------------------
    def _schedule_prepare(self) -> None:
        self._scaled_key = None
        self._prep_timer.start()
        self.update()

    def _sync_animation(self) -> None:
        should_run = self._particles.active and self.isVisible()
        if should_run and not self._tick_timer.isActive():
            self._last_tick = time.monotonic()
            self._tick_timer.start()
        elif not should_run and self._tick_timer.isActive():
            self._tick_timer.stop()

    def _on_tick(self) -> None:
        if not self._particles.active or not self.isVisible():
            self._tick_timer.stop()
            return
        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now
        self._particles.advance(dt)
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._particles.set_bounds(self.width(), self.height())
        self._schedule_prepare()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._prepare_background()
        self._sync_animation()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._tick_timer.stop()

    def _prepare_background(self) -> None:
        appearance = self._appearance
        w = max(1, int(self.width()))
        h = max(1, int(self.height()))
        bg_key = appearance["background"]
        mode = appearance["mode"]
        blur = int(appearance["blur"])
        cache_key = (bg_key, mode, blur, w, h)
        if self._scaled_pixmap is not None and self._scaled_key == cache_key:
            self._sync_animation()
            return

        image = resolve_wallpaper(bg_key, assets_dir=self._assets_dir)
        self._background_missing = image is None
        if image is None or image.isNull():
            image = render_wallpaper(DEFAULT_BACKGROUND, 1280, 800)

        self._is_dark_bg = _estimate_is_dark(image)

        if blur > 0:
            divisor = max(2.0, float(blur) * 0.9 + 1.5)
            small_w = max(48, int(image.width() / divisor))
            small_h = max(30, int(image.height() / divisor))
            image = image.scaled(
                small_w,
                small_h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ).scaled(
                image.width(),
                image.height(),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

        if mode == "fit":
            scaled_img = image.scaled(
                w, h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._scaled_pixmap = QPixmap.fromImage(scaled_img)
            self._scaled_offset = QPointF(
                (w - scaled_img.width()) / 2.0,
                (h - scaled_img.height()) / 2.0,
            )
        elif mode == "center":
            self._scaled_pixmap = QPixmap.fromImage(image)
            self._scaled_offset = QPointF(
                (w - image.width()) / 2.0,
                (h - image.height()) / 2.0,
            )
        else:
            scaled_img = image.scaled(
                w, h,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._scaled_pixmap = QPixmap.fromImage(scaled_img)
            self._scaled_offset = QPointF(
                (w - scaled_img.width()) / 2.0,
                (h - scaled_img.height()) / 2.0,
            )

        self._base_pixmap = self._scaled_pixmap
        self._scaled_key = cache_key
        self.update()
        self._sync_animation()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect())
        if self._corner_radius > 0:
            clip = QPainterPath()
            radius = min(self._corner_radius, rect.width() / 2.0, rect.height() / 2.0)
            clip.addRoundedRect(rect, radius, radius)
            painter.setClipPath(clip)
        base = QLinearGradient(0, 0, rect.width(), rect.height())
        base.setColorAt(0.0, QColor("#FFF8FC"))
        base.setColorAt(0.5, QColor("#F7F1FF"))
        base.setColorAt(1.0, QColor("#EFFAF5"))
        painter.fillRect(rect, QBrush(base))

        if self._scaled_pixmap is None and not self._prep_timer.isActive():
            self._prepare_background()
        if self._scaled_pixmap is not None and not self._scaled_pixmap.isNull():
            painter.drawPixmap(self._scaled_offset, self._scaled_pixmap)

        brightness = int(self._appearance["brightness"])
        if brightness != 100:
            amount = min(1.0, abs(brightness - 100) / 100.0 * 0.62)
            tone = 255 if brightness > 100 else 0
            painter.fillRect(rect, QColor(tone, tone, tone, int(255 * amount)))

        overlay = int(self._appearance["overlay"])
        if overlay > 0:
            alpha = int(255 * overlay / 100.0)
            if self._is_dark_bg:
                painter.fillRect(rect, QColor(22, 17, 41, alpha))
            else:
                painter.fillRect(rect, QColor(255, 249, 252, alpha))

        self._particles.paint(painter)
        painter.end()
