"""Hồ sơ giọng nói tập trung của Berry AI (Giọng nữ miền Bắc - Ngọc Lan).

Tách cấu hình giọng nói khỏi engine TTS. Tất cả 8 sắc thái cảm xúc sử dụng
CÙNG MỘT bản sắc giọng nữ miền Bắc (``speaker_id=0`` của model
``vi_VN-csa-voice-piper-v3-medium``, giấy phép MIT), chỉ điều chỉnh các tham số
mà Piper ``SynthesisConfig`` thực sự hỗ trợ:
- ``speaker_id``    – cố định 0 (Ngọc Lan, femalenorth-01) cho mọi cảm xúc
- ``length_scale``  – tốc độ nói (nhỏ hơn = nhanh hơn)
- ``noise_scale``   – độ mềm mại / biến thiên phát âm
- ``noise_w_scale`` – độ linh hoạt ngữ điệu
- ``volume``        – âm lượng
- ``pause_ms``      – khoảng nghỉ tự nhiên giữa các câu/đoạn
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from . import config

log = logging.getLogger(__name__)

_MIN_LENGTH_SCALE = 0.78
_MAX_LENGTH_SCALE = 1.32
_MIN_NOISE_SCALE = 0.35
_MAX_NOISE_SCALE = 0.90
_MIN_NOISE_W = 0.35
_MAX_NOISE_W = 0.95
_MIN_VOLUME = 0.75
_MAX_VOLUME = 1.00
_MIN_PAUSE_MS = 40
_MAX_PAUSE_MS = 450
_MIN_PITCH_SEMITONES = -6.0
_MAX_PITCH_SEMITONES = 6.0
_MIN_SPEECH_RATE = 0.75
_MAX_SPEECH_RATE = 1.35


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


@dataclass(frozen=True)
class VoiceIdentity:
    """Thông tin nhận diện giọng nữ miền Bắc của Berry."""

    name: str = "Berry Northern Female (Ngọc Lan)"
    language: str = "vi-VN"
    region: str = "Bắc"
    gender: str = "nữ"
    age: str = "20-24"
    timbre: str = "cao, sáng, trong trẻo, ngọt ngào, dịu dàng"
    engine: str = "piper"
    model: str = "vi_VN-csa-voice-piper-v3-medium"
    speaker_id: int = config.PIPER_SPEAKER_ID
    license: str = "MIT"


@dataclass(frozen=True)
class SpeakingStyle:
    """Phong cách nói nền (áp dụng chung cho mọi sắc thái)."""

    length_scale: float = 0.98
    noise_scale: float = 0.62
    noise_w_scale: float = 0.68
    volume: float = 1.00
    pause_ms: int = config.TTS_SENTENCE_PAUSE_MS
    pitch_shift_semitones: float = config.TTS_PITCH_SHIFT_SEMITONES
    speech_rate: float = config.TTS_SPEECH_RATE


@dataclass(frozen=True)
class EmotionStyle:
    """Điều chỉnh prosody tương đối theo từng sắc thái (cùng một speaker_id)."""

    speed: float = 1.00
    noise_scale: float = 0.62
    noise_w_scale: float = 0.68
    volume: float = 1.00
    pause_ms: int = 140


@dataclass(frozen=True)
class SynthesisParams:
    """Tham số cuối cùng truyền cho Piper SynthesisConfig và hậu xử lý Pitch."""

    length_scale: float
    noise_scale: float
    noise_w_scale: float
    volume: float
    speaker_id: int | None = 0
    pause_ms: int = 140
    pitch_shift_semitones: float = 0.0


DEFAULT_EMOTIONS: dict[str, EmotionStyle] = {
    "binh_thuong": EmotionStyle(speed=1.00, noise_scale=0.62, noise_w_scale=0.68, volume=1.00, pause_ms=140),
    "ngot_ngao": EmotionStyle(speed=0.92, noise_scale=0.56, noise_w_scale=0.64, volume=0.96, pause_ms=175),
    "tinh_nghich": EmotionStyle(speed=1.10, noise_scale=0.72, noise_w_scale=0.80, volume=1.00, pause_ms=115),
    "dang_yeu": EmotionStyle(speed=1.04, noise_scale=0.68, noise_w_scale=0.76, volume=0.98, pause_ms=130),
    "lam_nung": EmotionStyle(speed=0.90, noise_scale=0.64, noise_w_scale=0.74, volume=0.95, pause_ms=180),
    "ngai_ngung": EmotionStyle(speed=0.88, noise_scale=0.48, noise_w_scale=0.54, volume=0.90, pause_ms=210),
    "dong_cam": EmotionStyle(speed=0.86, noise_scale=0.50, noise_w_scale=0.58, volume=0.95, pause_ms=190),
    "dang_nghi": EmotionStyle(speed=0.98, noise_scale=0.42, noise_w_scale=0.46, volume=1.00, pause_ms=150),
    "vui": EmotionStyle(speed=1.12, noise_scale=0.72, noise_w_scale=0.78, volume=1.00, pause_ms=120),
    "hao_hung": EmotionStyle(speed=1.16, noise_scale=0.76, noise_w_scale=0.84, volume=1.00, pause_ms=110),
    "to_mo": EmotionStyle(speed=1.06, noise_scale=0.66, noise_w_scale=0.74, volume=1.00, pause_ms=130),
    "buon": EmotionStyle(speed=0.82, noise_scale=0.44, noise_w_scale=0.48, volume=0.91, pause_ms=220),
    "lo_lang": EmotionStyle(speed=1.05, noise_scale=0.64, noise_w_scale=0.66, volume=0.97, pause_ms=150),
    "nhac_nho": EmotionStyle(speed=0.97, noise_scale=0.52, noise_w_scale=0.56, volume=1.00, pause_ms=150),
    "buon_ngu": EmotionStyle(speed=0.78, noise_scale=0.40, noise_w_scale=0.44, volume=0.86, pause_ms=260),
}

DEFAULT_ALIASES: dict[str, str] = {
    "normal": "binh_thuong",
    "neutral": "binh_thuong",
    "binh_thuong": "binh_thuong",
    "binh": "binh_thuong",
    "lang_nghe": "binh_thuong",
    "sweet": "ngot_ngao",
    "sweet_tone": "ngot_ngao",
    "ngot_ngao": "ngot_ngao",
    "playful": "tinh_nghich",
    "tinh_nghich": "tinh_nghich",
    "le_luoi": "tinh_nghich",
    "cute": "dang_yeu",
    "dang_yeu": "dang_yeu",
    "affectionate": "lam_nung",
    "affection": "lam_nung",
    "love": "lam_nung",
    "tim": "lam_nung",
    "lam_nung": "lam_nung",
    "coy": "lam_nung",
    "shy": "ngai_ngung",
    "embarrassed": "ngai_ngung",
    "ngai_ngung": "ngai_ngung",
    "ngai": "ngai_ngung",
    "caring": "dong_cam",
    "empathetic": "dong_cam",
    "gentle": "dong_cam",
    "dong_cam": "dong_cam",
    "quan_tam": "dong_cam",
    "nho_nho": "dong_cam",
    "serious": "dang_nghi",
    "thinking": "dang_nghi",
    "proud": "dang_nghi",
    "confident": "dang_nghi",
    "dang_nghi": "dang_nghi",
    "tu_tin": "dang_nghi",
    "happy": "vui",
    "vui": "vui",
    "phan_khoi": "vui",
    "hap_hung": "vui",
    "nheo": "vui",
    "nhay_mat": "tinh_nghich",
    "excited": "hao_hung",
    "hao_hung": "hao_hung",
    "vui_mung": "hao_hung",
    "sao": "hao_hung",
    "curious": "to_mo",
    "to_mo": "to_mo",
    "ngac_nhien": "to_mo",
    "sad": "buon",
    "buon": "buon",
    "khoc": "buon",
    "lo_lang": "lo_lang",
    "gian": "dang_nghi",
    "so_hai": "lo_lang",
    "xoay": "lo_lang",
    "nhac_nho": "nhac_nho",
    "sleepy": "buon_ngu",
    "buon_ngu": "buon_ngu",
    "ngu": "buon_ngu",
    "met_moi": "buon_ngu",
}


@dataclass(frozen=True)
class VoiceProfile:
    """Cấu hình giọng nói tập trung, độc lập với engine."""

    identity: VoiceIdentity = field(default_factory=VoiceIdentity)
    style: SpeakingStyle = field(default_factory=SpeakingStyle)
    emotions: Mapping[str, EmotionStyle] = field(default_factory=lambda: dict(DEFAULT_EMOTIONS))
    aliases: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_ALIASES))

    def canonical_emotion(self, label: str | None) -> str:
        if not label:
            return "binh_thuong"
        key = str(label).strip().lower()
        target = self.aliases.get(key, key)
        return target if target in self.emotions else "binh_thuong"

    def emotion_style(self, label: str | None) -> EmotionStyle:
        return self.emotions[self.canonical_emotion(label)]

    def synth_params(self, label: str | None = None) -> SynthesisParams:
        """Tính tham số Piper cuối cùng, luôn giữ chung một speaker_id.

        ``speech_rate`` điều chỉnh tốc độ qua ``length_scale`` của Piper (độc lập pitch),
        còn ``pitch_shift_semitones`` được áp dụng riêng ở bước hậu xử lý WAV.
        """
        emo = self.emotion_style(label)
        speech_rate = _clamp(self.style.speech_rate, _MIN_SPEECH_RATE, _MAX_SPEECH_RATE)
        length_scale = self.style.length_scale / (max(0.5, emo.speed) * speech_rate)
        pitch = _clamp(
            self.style.pitch_shift_semitones,
            _MIN_PITCH_SEMITONES,
            _MAX_PITCH_SEMITONES,
        )
        return SynthesisParams(
            length_scale=round(_clamp(length_scale, _MIN_LENGTH_SCALE, _MAX_LENGTH_SCALE), 4),
            noise_scale=round(_clamp(emo.noise_scale, _MIN_NOISE_SCALE, _MAX_NOISE_SCALE), 4),
            noise_w_scale=round(_clamp(emo.noise_w_scale, _MIN_NOISE_W, _MAX_NOISE_W), 4),
            volume=round(_clamp(emo.volume, _MIN_VOLUME, _MAX_VOLUME), 4),
            speaker_id=self.identity.speaker_id,
            pause_ms=int(_clamp(emo.pause_ms, _MIN_PAUSE_MS, _MAX_PAUSE_MS)),
            pitch_shift_semitones=round(pitch, 3),
        )

    def describe(self) -> str:
        ident = self.identity
        return (
            f"{ident.name}: {ident.gender} {ident.age}, {ident.language} "
            f"({ident.region}), {ident.timbre}; engine={ident.engine}, "
            f"model={ident.model} (speaker_id={ident.speaker_id}, {ident.license})"
        )


DEFAULT_PROFILE = VoiceProfile()


def _coerce_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _coerce_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def from_dict(data: Mapping[str, Any], base: VoiceProfile | None = None) -> VoiceProfile:
    """Tạo profile từ dict JSON (data/voice_profile.json)."""
    base = base or DEFAULT_PROFILE
    identity_data = data.get("identity") or {}
    style_data = data.get("style") or {}
    ident_updates: dict[str, Any] = {}
    for key, value in identity_data.items():
        if key not in VoiceIdentity.__dataclass_fields__:
            continue
        if key == "speaker_id":
            ident_updates[key] = _coerce_int(value, base.identity.speaker_id)
        else:
            ident_updates[key] = str(value)
    identity = replace(base.identity, **ident_updates)

    style_updates: dict[str, Any] = {}
    for key, value in style_data.items():
        if key not in SpeakingStyle.__dataclass_fields__:
            continue
        if key == "pause_ms":
            style_updates[key] = _coerce_int(value, base.style.pause_ms)
        else:
            style_updates[key] = _coerce_float(value, getattr(base.style, key))
    style = replace(base.style, **style_updates)

    emotions = dict(base.emotions)
    for key, raw in (data.get("emotions") or {}).items():
        if not isinstance(raw, dict):
            continue
        fallback = emotions.get(key, EmotionStyle())
        emotions[str(key).strip().lower()] = EmotionStyle(
            speed=_coerce_float(raw.get("speed"), fallback.speed),
            noise_scale=_coerce_float(raw.get("noise_scale"), fallback.noise_scale),
            noise_w_scale=_coerce_float(raw.get("noise_w_scale"), fallback.noise_w_scale),
            volume=_coerce_float(raw.get("volume"), fallback.volume),
            pause_ms=_coerce_int(raw.get("pause_ms"), fallback.pause_ms),
        )
    aliases = dict(base.aliases)
    for key, value in (data.get("aliases") or {}).items():
        aliases[str(key).strip().lower()] = str(value).strip().lower()
    return VoiceProfile(identity=identity, style=style, emotions=emotions, aliases=aliases)


def load_profile(path: Path | str | None = None) -> VoiceProfile:
    """Đọc profile từ JSON nếu có; lỗi/không có -> profile mặc định."""
    if path is None:
        return DEFAULT_PROFILE
    profile_path = Path(path)
    if not profile_path.is_file():
        return DEFAULT_PROFILE
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("profile JSON phải là object")
        profile = from_dict(data)
        log.info("Đã nạp VoiceProfile từ %s", profile_path)
        return profile
    except Exception as exc:  # noqa: BLE001
        log.warning("VoiceProfile %s không hợp lệ (%s), dùng mặc định.", profile_path, exc)
        return DEFAULT_PROFILE
