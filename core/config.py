"""Đường dẫn và cấu hình dùng chung cho toàn bộ Berry."""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


def is_frozen() -> bool:
    """True khi đang chạy từ bản đóng gói PyInstaller (.exe)."""
    return bool(getattr(sys, "frozen", False))


def get_app_dir() -> Path:
    """Thư mục chứa ``Berry.exe`` (khi frozen) hoặc thư mục gốc repo (khi dev)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_dir() -> Path:
    """Thư mục tài nguyên nhúng (``_MEIPASS`` khi frozen) hoặc gốc repo (khi dev)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return get_app_dir()
    return Path(__file__).resolve().parent.parent


APP_DIR = get_app_dir()
RESOURCE_DIR = get_resource_dir()
BASE = APP_DIR

_LEGACY_DATA = BASE / "data"
_LEGACY_DATA_MARKERS = ("berry.db", "chat_history.json", "face_config.json")


def _is_dir_writable(path: Path) -> bool:
    """Kiểm tra thực tế khả năng ghi vào thư mục (tin cậy trên NTFS Windows)."""
    if not path.is_dir():
        return False
    probe = path / f".berry_write_probe_{os.getpid()}"
    try:
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def resolve_data_dir() -> Path:
    """Xác định thư mục dữ liệu Berry an toàn cho cả chế độ dev và bản đóng gói .exe.

    Thứ tự ưu tiên:
    1. Biến môi trường ``BERRY_DATA_DIR`` (tùy chỉnh tường minh).
    2. Khi frozen (``Berry.exe``): nếu ``APP_DIR / "data"`` đã tồn tại và ghi được,
       hoặc ``APP_DIR`` ghi được (chạy portable) → dùng ``APP_DIR / "data"``;
       ngược lại (vd cài trong ``C:\\Program Files`` chỉ đọc) → ``%LOCALAPPDATA%\\BerryAI\\data``.
    3. Khi dev: giữ nguyên tương thích cũ (``BASE / "data"`` nếu đã có dữ liệu,
       ngược lại ``%LOCALAPPDATA%\\BerryAI\\data`` trên Windows, dự phòng ``BASE / "data"``).
    """
    override = (os.environ.get("BERRY_DATA_DIR") or "").strip()
    if override:
        return Path(override).expanduser()

    if is_frozen():
        app_dir = get_app_dir()
        portable_data = app_dir / "data"
        if portable_data.is_dir():
            if _is_dir_writable(portable_data):
                return portable_data
        elif _is_dir_writable(app_dir):
            return portable_data
        if os.name == "nt":
            local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
            if local_app:
                return Path(local_app) / "BerryAI" / "data"
        return Path.home() / ".berry_ai" / "data"

    if any((_LEGACY_DATA / marker).exists() for marker in _LEGACY_DATA_MARKERS):
        return _LEGACY_DATA
    if os.name == "nt":
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            return Path(local_app) / "BerryAI" / "data"
    return _LEGACY_DATA


def resolve_resource_path(
    *parts: str,
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    resource_dir: Path | None = None,
) -> Path:
    """Tìm file/thư mục tài nguyên theo thứ tự ``APP_DIR`` → ``DATA`` → ``RESOURCE_DIR``."""
    a_dir = app_dir if app_dir is not None else get_app_dir()
    d_dir = data_dir if data_dir is not None else DATA
    r_dir = resource_dir if resource_dir is not None else get_resource_dir()

    rel = Path(*parts)
    candidates = [a_dir / rel, d_dir / rel, r_dir / rel]
    if not is_frozen():
        return candidates[0]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def resolve_models_dir(
    subdir: str = "",
    *,
    app_dir: Path | None = None,
    data_dir: Path | None = None,
    resource_dir: Path | None = None,
) -> Path:
    """Tìm thư mục ``models/<subdir>`` theo thứ tự ``APP_DIR`` → ``DATA`` → ``RESOURCE_DIR``."""
    parts = ("models", subdir) if subdir else ("models",)
    return resolve_resource_path(
        *parts,
        app_dir=app_dir,
        data_dir=data_dir,
        resource_dir=resource_dir,
    )


DATA = resolve_data_dir()
LOGS = DATA / "logs"
VOICE = DATA / "voice"
MODELS = resolve_models_dir("tts")
STT_MODELS_DIR = resolve_models_dir("stt")
SPEAKER_MODELS_DIR = resolve_models_dir("speaker")
WAKE_MODELS_DIR = resolve_models_dir("wake")

CONFIG_PATH = DATA / "face_config.json"
HISTORY_PATH = DATA / "chat_history.json"
DB_PATH = DATA / "berry.db"
LOG_PATH = LOGS / "berry_app.log"
GREET_MARKER = DATA / ".berry_last_greet"
EXCEL_PATH = DATA / "lich_cua_toi.xlsx"

_DEFAULT_PIPER_MODEL = MODELS / "vi_VN-csa-voice-piper-v3-medium.onnx"
_DEFAULT_PIPER_CONFIG = MODELS / "vi_VN-csa-voice-piper-v3-medium.onnx.json"
PIPER_MODEL = Path(os.environ.get("BERRY_TTS_MODEL", str(_DEFAULT_PIPER_MODEL)))
PIPER_CONFIG = Path(os.environ.get("BERRY_TTS_CONFIG", str(_DEFAULT_PIPER_CONFIG)))
try:
    PIPER_SPEAKER_ID = max(0, int(os.environ.get("BERRY_TTS_SPEAKER_ID", "0")))
except ValueError:
    PIPER_SPEAKER_ID = 0
try:
    TTS_SENTENCE_PAUSE_MS = max(0, min(600, int(os.environ.get("BERRY_TTS_PAUSE_MS", "140"))))
except ValueError:
    TTS_SENTENCE_PAUSE_MS = 140
try:
    TTS_PITCH_SHIFT_SEMITONES = max(
        -6.0, min(6.0, float(os.environ.get("BERRY_TTS_PITCH_SHIFT", "1.5")))
    )
except ValueError:
    TTS_PITCH_SHIFT_SEMITONES = 1.5
try:
    TTS_SPEECH_RATE = max(
        0.75, min(1.35, float(os.environ.get("BERRY_TTS_SPEECH_RATE", "1.06")))
    )
except ValueError:
    TTS_SPEECH_RATE = 1.06
# Hệ số tăng tốc độ nói Piper (nhân vào length_scale; < 1.0 là nói nhanh hơn).
# 0.80 nhanh hơn ~10.1% so với mức 0.89 trước đó; chặn sàn 0.78 để vẫn rõ chữ tiếng Việt.
try:
    PIPER_LENGTH_SCALE_FACTOR = max(
        0.72, min(1.15, float(os.environ.get("BERRY_PIPER_LENGTH_SCALE_FACTOR", "0.80")))
    )
except ValueError:
    PIPER_LENGTH_SCALE_FACTOR = 0.80
PIPER_MIN_LENGTH_SCALE = 0.78
PIPER_MAX_CHUNK_PAUSE_MS = 160

VOICE_PROFILE_PATH = DATA / "voice_profile.json"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("Biến môi trường %s=%r không phải số; dùng mặc định %s", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("Biến môi trường %s=%r không phải số nguyên; dùng mặc định %s", name, raw, default)
        return default


TTS_ALLOW_ONLINE = _env_bool("BERRY_TTS_ALLOW_ONLINE", False)
PIPER_PREWARM = _env_bool("BERRY_TTS_PREWARM", False)
PIPER_CPU_THREADS = max(1, min(8, _env_int("BERRY_PIPER_CPU_THREADS", 4)))
TTS_IDLE_UNLOAD_SECONDS = max(0.0, _env_float("BERRY_TTS_IDLE_UNLOAD", 600.0))

try:
    PIPER_CHUNK_LIMIT = max(80, int(os.environ.get("BERRY_TTS_CHUNK_LIMIT", "240")))
except ValueError:
    PIPER_CHUNK_LIMIT = 240

try:
    PIPER_SYNTH_TIMEOUT = max(5.0, float(os.environ.get("BERRY_TTS_TIMEOUT", "25")))
except ValueError:
    PIPER_SYNTH_TIMEOUT = 25.0

MEMORY_RECALL = _env_bool("BERRY_MEMORY_RECALL", True)
try:
    MEMORY_RECALL_LIMIT = max(0, min(5, int(os.environ.get("BERRY_MEMORY_LIMIT", "3"))))
except ValueError:
    MEMORY_RECALL_LIMIT = 3

MEMORY_DB_ENABLED = _env_bool("BERRY_MEMORY_DB", True)
try:
    MEMORY_MAX_FACTS = max(1, min(50, int(os.environ.get("BERRY_MEMORY_MAX_FACTS", "8"))))
except ValueError:
    MEMORY_MAX_FACTS = 8
try:
    MEMORY_MAX_ITEM_CHARS = max(
        80, min(1000, int(os.environ.get("BERRY_MEMORY_ITEM_CHARS", "240")))
    )
except ValueError:
    MEMORY_MAX_ITEM_CHARS = 240

try:
    LLM_NUM_CTX = max(2048, int(os.environ.get("BERRY_LLM_NUM_CTX", "4096")))
except ValueError:
    LLM_NUM_CTX = 4096

try:
    LLM_CHARS_PER_TOKEN = max(1.5, float(os.environ.get("BERRY_CHARS_PER_TOKEN", "2.4")))
except ValueError:
    LLM_CHARS_PER_TOKEN = 2.4
try:
    LLM_TOKEN_SAFETY_MARGIN = max(64, int(os.environ.get("BERRY_TOKEN_MARGIN", "192")))
except ValueError:
    LLM_TOKEN_SAFETY_MARGIN = 192

try:
    LLM_MAX_HISTORY_MESSAGES = max(
        0, min(50, int(os.environ.get("BERRY_MAX_HISTORY_MESSAGES", "12")))
    )
except ValueError:
    LLM_MAX_HISTORY_MESSAGES = 12
try:
    LLM_RECENT_HISTORY_PAIRS = max(
        1, min(10, int(os.environ.get("BERRY_RECENT_HISTORY_PAIRS", "2")))
    )
except ValueError:
    LLM_RECENT_HISTORY_PAIRS = 2
try:
    LLM_MAX_HISTORY_ITEM_CHARS = max(
        120, int(os.environ.get("BERRY_MAX_HISTORY_ITEM_CHARS", "800"))
    )
except ValueError:
    LLM_MAX_HISTORY_ITEM_CHARS = 800
try:
    LLM_MAX_USER_INPUT_CHARS = max(
        200, int(os.environ.get("BERRY_MAX_USER_INPUT_CHARS", "3000"))
    )
except ValueError:
    LLM_MAX_USER_INPUT_CHARS = 3000
try:
    LLM_MAX_MEMORY_TOKENS = max(
        64, int(os.environ.get("BERRY_MAX_MEMORY_TOKENS", "280"))
    )
except ValueError:
    LLM_MAX_MEMORY_TOKENS = 280
try:
    LLM_MAX_DOC_TOKENS = max(
        128, int(os.environ.get("BERRY_MAX_DOC_TOKENS", "650"))
    )
except ValueError:
    LLM_MAX_DOC_TOKENS = 650
try:
    LLM_MAX_AUX_TOKENS = max(
        64, int(os.environ.get("BERRY_MAX_AUX_TOKENS", "260"))
    )
except ValueError:
    LLM_MAX_AUX_TOKENS = 260

try:
    LLM_OUTPUT_CHAT = max(64, int(os.environ.get("BERRY_OUT_CHAT", "180")))
except ValueError:
    LLM_OUTPUT_CHAT = 180
try:
    LLM_OUTPUT_QUIET = max(48, int(os.environ.get("BERRY_OUT_QUIET", "80")))
except ValueError:
    LLM_OUTPUT_QUIET = 80
try:
    LLM_OUTPUT_EXPLAIN = max(96, int(os.environ.get("BERRY_OUT_EXPLAIN", "280")))
except ValueError:
    LLM_OUTPUT_EXPLAIN = 280
try:
    LLM_OUTPUT_TECHNICAL = max(96, int(os.environ.get("BERRY_OUT_TECHNICAL", "360")))
except ValueError:
    LLM_OUTPUT_TECHNICAL = 360
try:
    LLM_OUTPUT_CREATIVE = max(96, int(os.environ.get("BERRY_OUT_CREATIVE", "450")))
except ValueError:
    LLM_OUTPUT_CREATIVE = 450

LLM_STREAM = _env_bool("BERRY_LLM_STREAM", True)
try:
    LLM_STREAM_BATCH_MS = max(0, int(os.environ.get("BERRY_STREAM_BATCH_MS", "30")))
except ValueError:
    LLM_STREAM_BATCH_MS = 30
try:
    LLM_STREAM_BATCH_CHARS = max(1, int(os.environ.get("BERRY_STREAM_BATCH_CHARS", "24")))
except ValueError:
    LLM_STREAM_BATCH_CHARS = 24
LLM_STREAM_REQUIRE_DONE = _env_bool("BERRY_STREAM_REQUIRE_DONE", True)

ANTI_REPEAT_RETRY = _env_bool("BERRY_ANTI_REPEAT_RETRY", True)
try:
    LLM_REPEAT_PENALTY = min(
        1.5, max(1.0, float(os.environ.get("BERRY_REPEAT_PENALTY", "1.08")))
    )
except ValueError:
    LLM_REPEAT_PENALTY = 1.08
try:
    LLM_REPEAT_LAST_N = max(
        0, int(os.environ.get("BERRY_REPEAT_LAST_N", "128"))
    )
except ValueError:
    LLM_REPEAT_LAST_N = 128

PROACTIVE_ENABLED_DEFAULT = _env_bool("BERRY_PROACTIVE_ENABLED", True)
# RC-3: mặc định LOW (lần 1 sau 30-45s, gap 45-110s) thay vì HIGH (10-15s/15-40s)
# để không phá mạch hội thoại khi người dùng chỉ ngừng nghĩ vài chục giây.
# Người dùng vẫn bật lại HIGH qua Settings / biến môi trường.
PROACTIVE_ATTENTION_LEVEL = os.environ.get("BERRY_PROACTIVE_LEVEL", "LOW").strip().upper()
if PROACTIVE_ATTENTION_LEVEL not in ("HIGH", "MEDIUM", "LOW", "OFF"):
    log.warning(
        "BERRY_PROACTIVE_LEVEL=%r không hợp lệ; dùng HIGH",
        PROACTIVE_ATTENTION_LEVEL,
    )
    PROACTIVE_ATTENTION_LEVEL = "HIGH"
try:
    PROACTIVE_QUIET_AFTER_STREAK = max(
        3, min(12, int(os.environ.get("BERRY_PROACTIVE_STREAK_LIMIT", "6")))
    )
except ValueError:
    PROACTIVE_QUIET_AFTER_STREAK = 6
try:
    PROACTIVE_QUIET_REST_SECONDS = max(
        60.0, float(os.environ.get("BERRY_PROACTIVE_QUIET_REST", "150"))
    )
except ValueError:
    PROACTIVE_QUIET_REST_SECONDS = 150.0
try:
    PROACTIVE_CURIOUS_AFTER = max(
        5.0, float(os.environ.get("BERRY_PROACTIVE_CURIOUS", "10"))
    )
except ValueError:
    PROACTIVE_CURIOUS_AFTER = 10.0
try:
    PROACTIVE_PLAYFUL_AFTER = max(
        PROACTIVE_CURIOUS_AFTER + 10.0,
        float(os.environ.get("BERRY_PROACTIVE_PLAYFUL", "50")),
    )
except ValueError:
    PROACTIVE_PLAYFUL_AFTER = max(PROACTIVE_CURIOUS_AFTER + 10.0, 50.0)
try:
    PROACTIVE_SLEEPY_AFTER = max(
        PROACTIVE_PLAYFUL_AFTER + 30.0,
        float(os.environ.get("BERRY_PROACTIVE_SLEEPY", "300")),
    )
except ValueError:
    PROACTIVE_SLEEPY_AFTER = max(PROACTIVE_PLAYFUL_AFTER + 30.0, 300.0)
try:
    PROACTIVE_MIN_GAP = max(
        10.0, float(os.environ.get("BERRY_PROACTIVE_MIN_GAP", "15"))
    )
except ValueError:
    PROACTIVE_MIN_GAP = 15.0
try:
    PROACTIVE_MAX_GAP = max(
        PROACTIVE_MIN_GAP + 5.0,
        float(os.environ.get("BERRY_PROACTIVE_MAX_GAP", "25")),
    )
except ValueError:
    PROACTIVE_MAX_GAP = max(PROACTIVE_MIN_GAP + 5.0, 25.0)
try:
    PROACTIVE_LLM_MIN_INTERVAL = max(
        25.0, float(os.environ.get("BERRY_PROACTIVE_LLM_MIN_INTERVAL", "45"))
    )
except ValueError:
    PROACTIVE_LLM_MIN_INTERVAL = 45.0
PERSONALITY_PERSIST = _env_bool("BERRY_PERSONALITY_PERSIST", True)

PROACTIVE_IDLE_SECONDS = PROACTIVE_CURIOUS_AFTER
PROACTIVE_COOLDOWN_SECONDS = PROACTIVE_MIN_GAP

PROACTIVE_USE_LLM = _env_bool("BERRY_PROACTIVE_USE_LLM", True)
try:
    PROACTIVE_LLM_TIMEOUT = max(
        5.0, min(90.0, float(os.environ.get("BERRY_PROACTIVE_LLM_TIMEOUT", "30")))
    )
except ValueError:
    PROACTIVE_LLM_TIMEOUT = 30.0
try:
    PROACTIVE_LLM_NUM_PREDICT = max(
        30, min(240, int(os.environ.get("BERRY_PROACTIVE_LLM_NUM_PREDICT", "140")))
    )
except ValueError:
    PROACTIVE_LLM_NUM_PREDICT = 140
try:
    PROACTIVE_LLM_PROBABILITY = min(
        1.0, max(0.0, float(os.environ.get("BERRY_PROACTIVE_LLM_PROBABILITY", "0.35")))
    )
except ValueError:
    PROACTIVE_LLM_PROBABILITY = 0.35

# Cơ chế gọi 2 nhịp -> dỗi tự ẩn xuống khay hệ thống -> đánh thức trách móc
IDLE_POUT_ENABLED = _env_bool("BERRY_IDLE_POUT_ENABLED", True)
IDLE_POUT_NUDGE_1_SEC = max(5.0, _env_float("BERRY_IDLE_POUT_NUDGE_1_SEC", 20.0))
IDLE_POUT_NUDGE_2_SEC = max(
    IDLE_POUT_NUDGE_1_SEC + 10.0,
    _env_float("BERRY_IDLE_POUT_NUDGE_2_SEC", 40.0),
)
IDLE_POUT_HIDE_SEC = max(
    IDLE_POUT_NUDGE_2_SEC + 10.0,
    _env_float("BERRY_IDLE_POUT_HIDE_SEC", 60.0),
)
IDLE_POUT_SCOLD_HOLD_SEC = max(
    2.0, min(8.0, _env_float("BERRY_IDLE_POUT_SCOLD_HOLD_SEC", 4.0))
)
IDLE_POUT_USE_LLM_NUDGE2 = _env_bool("BERRY_IDLE_POUT_USE_LLM_NUDGE2", True)
IDLE_POUT_KEEP_WAKE_WORD = _env_bool("BERRY_IDLE_POUT_KEEP_WAKE_WORD", True)
IDLE_POUT_HOTKEY = (os.environ.get("BERRY_IDLE_POUT_HOTKEY", "Ctrl+Alt+B") or "").strip()

CAMERA_ENABLED_DEFAULT = _env_bool("BERRY_CAMERA_ENABLED", False)
try:
    CAMERA_INDEX = max(0, int(os.environ.get("BERRY_CAMERA_INDEX", "0")))
except ValueError:
    CAMERA_INDEX = 0
try:
    CAMERA_FPS = min(15.0, max(2.0, float(os.environ.get("BERRY_CAMERA_FPS", "6"))))
except ValueError:
    CAMERA_FPS = 6.0
try:
    CAMERA_PROCESS_WIDTH = min(640, max(160, int(os.environ.get("BERRY_CAMERA_WIDTH", "320"))))
except ValueError:
    CAMERA_PROCESS_WIDTH = 320
try:
    CAMERA_WAVE_COOLDOWN = max(5.0, float(os.environ.get("BERRY_CAMERA_WAVE_COOLDOWN", "30")))
except ValueError:
    CAMERA_WAVE_COOLDOWN = 30.0
try:
    CAMERA_PRESENCE_GREET_COOLDOWN = max(
        60.0, float(os.environ.get("BERRY_CAMERA_GREET_COOLDOWN", "300"))
    )
except ValueError:
    CAMERA_PRESENCE_GREET_COOLDOWN = 300.0

ACTIVE_SECONDS = 60.0
RESTING_SECONDS = 300.0
TOOLBAR_HIDE_DELAY_MS = 420

MODEL = os.environ.get("BERRY_MODEL", "qwen3.5:2b-q4_K_M")
TTS_VOICE = os.environ.get("BERRY_TTS_VOICE", "vi-VN-HoaiMyNeural")
TTS_RATE = os.environ.get("BERRY_TTS_RATE", "-4%")
STT_LANGUAGE = os.environ.get("BERRY_STT_LANGUAGE", "vi-VN")
STT_ENGINE = os.environ.get("BERRY_STT_ENGINE", "auto").strip().lower()
STT_WHISPER_MODEL = os.environ.get("BERRY_STT_WHISPER_MODEL", "base").strip()
STT_WHISPER_CPU_THREADS = max(1, min(8, _env_int("BERRY_STT_CPU_THREADS", 2)))
STT_IDLE_UNLOAD_SECONDS = max(0.0, _env_float("BERRY_STT_IDLE_UNLOAD", 600.0))
STT_WHISPER_BEAM_SIZE = max(1, min(8, _env_int("BERRY_STT_BEAM_SIZE", 5)))
STT_WHISPER_INITIAL_PROMPT = os.environ.get(
    "BERRY_STT_INITIAL_PROMPT",
    "Chào Berry. Xin chào Berry. Berry ơi.",
)

EDGE_EMOTION_RATE: dict[str, int] = {
    "vui": 6,
    "hao_hung": 9,
    "tinh_nghich": 7,
    "to_mo": 4,
    "ngot_ngao": -3,
    "ngai_ngung": -5,
    "dong_cam": -4,
    "dang_nghi": 0,
    "buon_ngu": -8,
    "lo_lang": 5,
}
EDGE_EMOTION_VOLUME: dict[str, int] = {
    "ngai_ngung": -6,
    "buon_ngu": -10,
    "ngot_ngao": -2,
    "dong_cam": -2,
}

try:
    CHAT_HISTORY_RETENTION_DAYS = max(
        0, int(os.environ.get("BERRY_CHAT_HISTORY_RETENTION_DAYS", "30"))
    )
except ValueError:
    CHAT_HISTORY_RETENTION_DAYS = 30
try:
    CHAT_HISTORY_PURGE_INTERVAL_MIN = max(
        10, int(os.environ.get("BERRY_CHAT_HISTORY_PURGE_MIN", "60"))
    )
except ValueError:
    CHAT_HISTORY_PURGE_INTERVAL_MIN = 60

try:
    LLM_TIMEOUT = float(os.environ.get("BERRY_LLM_TIMEOUT", "180"))
except ValueError:
    LLM_TIMEOUT = 180.0

try:
    LLM_KEEP_ALIVE = int(os.environ.get("BERRY_LLM_KEEP_ALIVE", "-1"))
except ValueError:
    LLM_KEEP_ALIVE = -1

LOCK_PORT = 52731
GREET_COOLDOWN = 20 * 60

VAD_INITIAL_TIMEOUT = _env_float("BERRY_VAD_INITIAL_TIMEOUT", 6.5)
VAD_MAX_SECONDS = _env_float("BERRY_VAD_MAX_SECONDS", 25.0)
VAD_SILENCE_SECONDS = _env_float("BERRY_VAD_SILENCE_SECONDS", 1.3)
VAD_HESITATION_SILENCE_SECONDS = _env_float("BERRY_VAD_HESITATION_SILENCE", 2.6)
VAD_PRE_ROLL_SECONDS = _env_float("BERRY_VAD_PRE_ROLL", 0.45)
VAD_MIN_THRESHOLD_DB = _env_float("BERRY_VAD_MIN_DB", -48.0)
VAD_MIN_SPEECH_SECONDS = _env_float("BERRY_VAD_MIN_SPEECH", 0.28)

BARGE_IN_ENABLED = _env_bool("BERRY_BARGE_IN", True)
BARGE_IN_MIN_DB = _env_float("BERRY_BARGE_IN_MIN_DB", -26.0)
BARGE_IN_DURATION_MS = _env_int("BERRY_BARGE_IN_MS", 330)

MIC_AUTO_START = _env_bool("BERRY_MIC_AUTO_START", False)
ALWAYS_ON_LISTENING = _env_bool("BERRY_ALWAYS_ON", False)
WAKE_WORD_ENABLED = _env_bool("BERRY_WAKE_WORD", True)
WAKE_COOLDOWN_SECONDS = 0.45
WAKE_FINAL_ONLY = _env_bool("BERRY_WAKE_FINAL_ONLY", True)
WAKE_MIN_VOICED_SECONDS = _env_float("BERRY_WAKE_MIN_SECONDS", 0.30)
WAKE_MAX_VOICED_SECONDS = _env_float("BERRY_WAKE_MAX_SECONDS", 1.05)
MIC_DEVICE_INDEX = _env_int("BERRY_MIC_DEVICE", -1)

OWNER_VOICEPRINT_PATH = VOICE / "owner_voiceprint.bin"
SPEAKER_OWNER_THRESHOLD = _env_float("BERRY_SPEAKER_OWNER_TH", 0.93)
SPEAKER_OTHER_THRESHOLD = _env_float("BERRY_SPEAKER_OTHER_TH", 0.78)
SPEAKER_BARGE_IN_THRESHOLD = _env_float("BERRY_SPEAKER_BARGE_TH", 0.93)
SPEAKER_OWNER_Z_MIN = _env_float("BERRY_SPEAKER_Z_MIN", -2.0)
SPEAKER_ALLOW_OTHER_REPLY = _env_bool("BERRY_ALLOW_OTHER_REPLY", False)

# Ngưỡng cho mô hình GMM-UBM (điểm LLR trung bình mỗi khung, thang khác cosine).
# Giá trị chọn từ đánh giá held-out: giọng chủ nhân 2.0–2.9, giọng lạ tối đa
# ~1.7 với UBM 32 thành phần. Chỉnh qua biến môi trường khi cần hiệu chuẩn lại.
SPEAKER_UBM_OWNER_THRESHOLD = _env_float("BERRY_SPEAKER_UBM_OWNER_TH", 1.0)
SPEAKER_UBM_OTHER_THRESHOLD = _env_float("BERRY_SPEAKER_UBM_OTHER_TH", -0.5)
SPEAKER_UBM_BARGE_THRESHOLD = _env_float("BERRY_SPEAKER_UBM_BARGE_TH", 1.2)

ENROLL_SAMPLE_COUNT = max(3, min(10, _env_int("BERRY_ENROLL_SAMPLES", 6)))
ENROLL_MAX_ATTEMPTS = max(1, min(5, _env_int("BERRY_ENROLL_ATTEMPTS", 3)))

CONTEXT_INTELLIGENCE_ENABLED = _env_bool("BERRY_CONTEXT_INTELLIGENCE", True)
EMOTIONAL_RESPONSE_ENABLED = _env_bool("BERRY_EMOTIONAL_RESPONSE", True)
MEMORY_RETENTION_DAYS = max(0, _env_int("BERRY_MEMORY_RETENTION_DAYS", 90))

# Cửa sổ bù lời nhắc lịch sau khi máy ngủ/mở ứng dụng muộn (phút).
# Mặc định 720 phút = 12 giờ, chỉ áp dụng cho lịch đã bắt đầu trong ngày.
SCHEDULER_CATCHUP_MINUTES = max(
    0, _env_int("BERRY_SCHEDULER_CATCHUP_MINUTES", 720)
)


def ensure_dirs() -> None:
    """Tạo các thư mục dữ liệu nếu chưa có."""
    for path in (DATA, LOGS, VOICE, MODELS):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Cài đặt Giao tiếp & Xưng hô (V1) — dùng chung cho LLM, Proactive, UI
# ---------------------------------------------------------------------------

COMM_DEFAULT_CHAR_NAME = "Berry"
COMM_DEFAULT_BOT_PRONOUN = "mình"
COMM_DEFAULT_USER_PRONOUN = "bạn"
COMM_NAME_MAX_LEN = 24
COMM_PRONOUN_MAX_LEN = 16

COMM_PRESETS: dict[str, tuple[str, str]] = {
    "friendly": ("mình", "bạn"),
    "polite_male": ("em", "anh"),
    "polite_female": ("em", "chị"),
    "bestie": ("tớ", "cậu"),
}

COMM_PRESET_LABELS: tuple[tuple[str, str], ...] = (
    ("friendly", "Thân thiện (mình – bạn)"),
    ("polite_male", "Lễ phép (em – anh)"),
    ("polite_female", "Lễ phép (em – chị)"),
    ("bestie", "Bạn thân (tớ – cậu)"),
    ("custom", "Tùy chỉnh"),
)

_COMM_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\[\]<>]+")
_COMM_MULTI_SPACE_RE = re.compile(r"\s+")


def sanitize_comm_field(value: object, *, max_len: int, default: str = "") -> str:
    """Chuẩn hóa và lọc ký tự phá cấu trúc prompt/tag cho tên & đại từ."""
    if value is None:
        return default
    raw = str(value)
    cleaned = _COMM_FORBIDDEN_CHARS_RE.sub(" ", raw)
    cleaned = _COMM_MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].strip()
    return cleaned or default


def capitalize_first(text: str) -> str:
    """Viết hoa chữ cái đầu tiên, giữ nguyên phần còn lại (không làm thường tên riêng)."""
    if not text:
        return ""
    return text[0].upper() + text[1:]


@dataclass(frozen=True)
class CommunicationSettings:
    """Cấu hình tên nhân vật, tên người dùng và cặp đại từ xưng hô."""

    char_name: str = COMM_DEFAULT_CHAR_NAME
    user_name: str = ""
    preset: str = "friendly"
    bot_pronoun: str = COMM_DEFAULT_BOT_PRONOUN
    user_pronoun: str = COMM_DEFAULT_USER_PRONOUN

    @classmethod
    def from_dict(cls, raw: dict | None) -> "CommunicationSettings":
        """Đọc tương thích ngược từ ``face_config.json`` cũ (có hoặc chưa có mục ``communication``)."""
        if not isinstance(raw, dict):
            return cls()
        src = raw.get("communication") if isinstance(raw.get("communication"), dict) else raw
        if not isinstance(src, dict):
            return cls()

        char_name = sanitize_comm_field(
            src.get("char_name"),
            max_len=COMM_NAME_MAX_LEN,
            default=COMM_DEFAULT_CHAR_NAME,
        )
        user_name = sanitize_comm_field(
            src.get("user_name"),
            max_len=COMM_NAME_MAX_LEN,
            default="",
        )
        raw_preset = str(src.get("preset") or "").strip().lower()

        if raw_preset in COMM_PRESETS and (
            "bot_pronoun" not in src and "user_pronoun" not in src
        ):
            bot_p, user_p = COMM_PRESETS[raw_preset]
        else:
            bot_p = sanitize_comm_field(
                src.get("bot_pronoun"),
                max_len=COMM_PRONOUN_MAX_LEN,
                default=COMM_DEFAULT_BOT_PRONOUN,
            )
            user_p = sanitize_comm_field(
                src.get("user_pronoun"),
                max_len=COMM_PRONOUN_MAX_LEN,
                default=COMM_DEFAULT_USER_PRONOUN,
            )

        matched_preset = "custom"
        for key, (pb, pu) in COMM_PRESETS.items():
            if bot_p.lower() == pb and user_p.lower() == pu:
                matched_preset = key
                break
        preset = matched_preset if raw_preset != "custom" else "custom"
        return cls(
            char_name=char_name,
            user_name=user_name,
            preset=preset,
            bot_pronoun=bot_p,
            user_pronoun=user_p,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "char_name": self.char_name,
            "user_name": self.user_name,
            "preset": self.preset,
            "bot_pronoun": self.bot_pronoun,
            "user_pronoun": self.user_pronoun,
        }

    def is_default_pronouns(self) -> bool:
        return (
            self.bot_pronoun.lower() == COMM_DEFAULT_BOT_PRONOUN
            and self.user_pronoun.lower() == COMM_DEFAULT_USER_PRONOUN
        )

    def is_fully_default(self) -> bool:
        return (
            self.char_name == COMM_DEFAULT_CHAR_NAME
            and not self.user_name
            and self.is_default_pronouns()
        )

    def user_address(self, *, capitalize: bool = False) -> str:
        """Tạo cụm gọi người dùng tự nhiên (vd: 'anh An' nếu có tên, hoặc 'bạn')."""
        base = f"{self.user_pronoun} {self.user_name}" if self.user_name else self.user_pronoun
        return capitalize_first(base) if capitalize else base


_ACTIVE_COMMUNICATION = CommunicationSettings()


def get_communication_settings() -> CommunicationSettings:
    """Trả về cấu hình Giao tiếp & Xưng hô đang áp dụng ở runtime."""
    return _ACTIVE_COMMUNICATION


def set_communication_settings(
    settings: CommunicationSettings | dict | None,
) -> CommunicationSettings:
    """Cập nhật cấu hình Giao tiếp & Xưng hô ngay tại runtime (không cần khởi động lại)."""
    global _ACTIVE_COMMUNICATION
    if isinstance(settings, CommunicationSettings):
        _ACTIVE_COMMUNICATION = settings
    else:
        _ACTIVE_COMMUNICATION = CommunicationSettings.from_dict(settings)
    return _ACTIVE_COMMUNICATION


def format_comm_text(
    template: str,
    settings: CommunicationSettings | None = None,
) -> str:
    """Định dạng chuỗi mẫu theo ``CommunicationSettings`` (hỗ trợ viết hoa đầu câu chuẩn)."""
    comm = settings or get_communication_settings()
    mapping = {
        "char_name": comm.char_name,
        "Char_name": capitalize_first(comm.char_name),
        "user_name": comm.user_name,
        "user_name_opt": f" {comm.user_name}" if comm.user_name else "",
        "bot": comm.bot_pronoun,
        "Bot": capitalize_first(comm.bot_pronoun),
        "user": comm.user_pronoun,
        "User": capitalize_first(comm.user_pronoun),
        "user_call": comm.user_address(capitalize=False),
        "User_call": comm.user_address(capitalize=True),
    }
    text = template.format(**mapping)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return _COMM_MULTI_SPACE_RE.sub(" ", text).strip()


_LEGACY_COMPOUND_WHITELIST = (
    # Nhóm "bạn" (xếp cụm dài trước cụm ngắn)
    "bạn đồng hành",
    "bạn cùng phòng",
    "bạn cùng lớp",
    "bạn thân",
    "bạn bè",
    "bạn cũ",
    "bạn học",
    "bạn trai",
    "bạn gái",
    "bạn đời",
    "tình bạn",
    "kết bạn",
    "hội bạn",
    "nhóm bạn",
    "đám bạn",
    # Nhóm "mình"
    "giật mình",
    "một mình",
    "tự mình",
    "chính mình",
    "mình mẩy",
    "hết mình",
    "quên mình",
    "rùng mình",
    "vươn mình",
    "thu mình",
    "chuyển mình",
)
_LEGACY_COMPOUND_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(w) for w in _LEGACY_COMPOUND_WHITELIST) + r")(?!\w)",
    re.IGNORECASE,
)
_LEGACY_MINH_RE = re.compile(r"(?<!\w)([Mm])ình(?!\w)")
_LEGACY_BAN_RE = re.compile(r"(?<!\w)([Bb])ạn(?!\w)")
_LEGACY_BERRY_RE = re.compile(r"(?<!\w)Berry(?!\w)")


def adapt_legacy_vietnamese(
    text: str,
    settings: CommunicationSettings | None = None,
) -> str:
    """Chuyển câu mẫu tiếng Việt cũ ('Berry'/'mình'/'bạn') sang cấu hình xưng hô hiện hành."""
    comm = settings or get_communication_settings()
    if not text or comm.is_fully_default():
        return text

    stashed: list[str] = []

    def _stash(match: re.Match) -> str:
        stashed.append(match.group(0))
        return f"\x00C{len(stashed) - 1}\x00"

    out = _LEGACY_COMPOUND_RE.sub(_stash, text)
    if comm.char_name != COMM_DEFAULT_CHAR_NAME:
        out = _LEGACY_BERRY_RE.sub(lambda _m: comm.char_name, out)
    if not comm.is_default_pronouns():
        bot_lo = comm.bot_pronoun
        bot_hi = capitalize_first(comm.bot_pronoun)
        user_lo = comm.user_pronoun
        user_hi = capitalize_first(comm.user_pronoun)
        out = _LEGACY_MINH_RE.sub(
            lambda m: bot_hi if m.group(1) == "M" else bot_lo,
            out,
        )
        out = _LEGACY_BAN_RE.sub(
            lambda m: user_hi if m.group(1) == "B" else user_lo,
            out,
        )
    for idx, original in enumerate(stashed):
        out = out.replace(f"\x00C{idx}\x00", original)
    return out


def preview_communication_lines(
    settings: CommunicationSettings | None = None,
) -> tuple[str, str]:
    """Trả 2 câu xem trước trực tiếp (1 câu chào + 1 câu bắt chuyện/dỗi) cho hộp thoại Cài đặt."""
    comm = settings or get_communication_settings()
    greeting = format_comm_text(
        "Chào {user_call}! {Char_name} ở đây nè, hôm nay của {user} thế nào?",
        comm,
    )
    pout = format_comm_text(
        "Này {user_call}, {bot} gọi từ nãy giờ mà {user} im re đó nha!",
        comm,
    )
    return greeting, pout
