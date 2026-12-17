"""Điều phối trò chuyện chủ động của Berry.

Toàn bộ việc đếm thời gian, chọn trạng thái, chọn câu thoại và chống lặp
được làm bằng Python. Module **không gọi LLM** và **không import Qt**.

Luồng trạng thái:
    ACTIVE  --(45s không tương tác)-->  CURIOUS
    CURIOUS --(120s)---------------->  PLAYFUL
    PLAYFUL --(480s)---------------->  SLEEPY
    bất kỳ  --(người dùng tương tác)-->  ACTIVE
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from . import config, db
from .personality import CompanionReply
from .text_utils import fold_compact as _fold

log = logging.getLogger(__name__)


class AttentionState(str, Enum):
    """Trạng thái Attention System (chủ động tìm kiếm sự chú ý)."""

    ACTIVE_CONVERSATION = "ACTIVE_CONVERSATION"
    WAITING_FOR_ATTENTION = "WAITING_FOR_ATTENTION"
    SEEKING_ATTENTION = "SEEKING_ATTENTION"
    QUIET = "QUIET"


ATTENTION_LEVELS: tuple[str, ...] = ("HIGH", "MEDIUM", "LOW", "OFF")

ATTENTION_SCHEDULES: dict[str, dict] = {
    "HIGH": {
        "first": (10.0, 15.0),
        "steps": ((15.0, 20.0), (20.0, 30.0), (25.0, 40.0)),
        "streak_limit": 6,
        "quiet_rest": (120.0, 180.0),
    },
    "MEDIUM": {
        "first": (18.0, 25.0),
        "steps": ((25.0, 35.0), (35.0, 50.0), (45.0, 65.0)),
        "streak_limit": 4,
        "quiet_rest": (180.0, 240.0),
    },
    "LOW": {
        "first": (30.0, 45.0),
        "steps": ((45.0, 65.0), (60.0, 90.0), (75.0, 110.0)),
        "streak_limit": 3,
        "quiet_rest": (240.0, 360.0),
    },
    "OFF": {
        "first": (3600.0, 3600.0),
        "steps": ((3600.0, 3600.0),),
        "streak_limit": 0,
        "quiet_rest": (3600.0, 3600.0),
    },
}

EVERYDAY_TOPIC_GROUPS: dict[str, str] = {
    "daily_life": "Sinh hoạt hằng ngày (ăn uống, món yêu thích, ngủ nghỉ, thói quen sáng/tối, chuyện nhỏ trong ngày)",
    "entertainment": "Giải trí (phim ảnh, âm nhạc, trò chơi, hoạt hình, nhân vật thú vị, chuyện hài)",
    "curiosity_discovery": "Tò mò & khám phá (điều kỳ lạ, kiến thức thú vị, hiện tượng tự nhiên, câu hỏi giả định, khoa học phổ thông)",
    "hobbies_experiences": "Sở thích & trải nghiệm (du lịch, thiên nhiên, động vật, đồ ăn, thời tiết, địa điểm thú vị)",
    "playful_fun": "Trò chuyện vui vẻ (câu đố, trò chơi bằng lời nói, tình huống hài hước, tranh luận vui, tưởng tượng)",
    "personal_chat": "Trò chuyện cá nhân (điều bạn từng chia sẻ, sở thích đã xác nhận, trải nghiệm cá nhân)",
}

ATTENTION_STYLES: dict[str, str] = {
    "call_out": "Gọi người dùng tự nhiên, thân thiện (kiểu 'Ê, bạn ơi!', 'Này, còn ở đó không?')",
    "playful_tease": "Tinh nghịch, trêu nhẹ vui vẻ (không gây áp lực, không trách móc thật)",
    "coy_affection": "Làm nũng nhẹ nhàng, dễ thương (giữ ranh giới lành mạnh, không bi lụy)",
    "open_topic": "Tự mở một chủ đề đời thường thú vị theo nhóm chủ đề gợi ý",
    "mini_story": "Chủ động kể một chuyện ngắn vui, kiến thức thú vị hoặc tình huống giả định",
}


class ProactiveState(str, Enum):
    ACTIVE = "ACTIVE"
    WAITING = "WAITING"
    CURIOUS = "CURIOUS"
    PLAYFUL = "PLAYFUL"
    SLEEPY = "SLEEPY"
    WAKE_UP = "WAKE_UP"


_CANONICAL_STAGE_NAMES: dict[ProactiveState, str] = {
    ProactiveState.ACTIVE: "ACTIVE",
    ProactiveState.WAITING: "IDLE_WAITING",
    ProactiveState.CURIOUS: "IDLE_CURIOUS",
    ProactiveState.PLAYFUL: "IDLE_PLAYFUL",
    ProactiveState.SLEEPY: "IDLE_SLEEPY",
    ProactiveState.WAKE_UP: "WAKE_UP",
}


def canonical_stage(state: ProactiveState | str) -> str:
    """Trả tên trạng thái chuẩn Personality 2.0 (ACTIVE/IDLE_*/WAKE_UP)."""
    if isinstance(state, ProactiveState):
        return _CANONICAL_STAGE_NAMES.get(state, state.value)
    key = str(state or "").strip().upper()
    for st, canon in _CANONICAL_STAGE_NAMES.items():
        if key in (st.value, canon):
            return canon
    return "ACTIVE"


@dataclass(frozen=True)
class ProactiveSettings:
    """Các mốc thời gian có thể cấu hình qua biến môi trường hoặc Settings."""

    curious_after: float = 10.0
    playful_after: float = 50.0
    sleepy_after: float = 300.0
    min_gap: float = 15.0
    max_gap: float = 25.0
    wake_greeting_cooldown: float = 180.0
    waiting_after: float = 4.0
    enabled: bool = True
    return_greeting_enabled: bool = True
    quiet_hours_enabled: bool = False
    quiet_hours_start: int | str = 23
    quiet_hours_end: int | str = 7
    max_per_hour: int = 60
    frequency_level: str = "HIGH"
    streak_limit: int = 6
    quiet_rest_seconds: float = 150.0

    @classmethod
    def from_config(cls) -> "ProactiveSettings":
        level = str(getattr(config, "PROACTIVE_ATTENTION_LEVEL", "HIGH")).strip().upper()
        if level not in ATTENTION_LEVELS:
            level = "HIGH"
        curious = float(config.PROACTIVE_CURIOUS_AFTER)
        playful = max(curious + 10.0, float(config.PROACTIVE_PLAYFUL_AFTER))
        sleepy = max(playful + 30.0, float(config.PROACTIVE_SLEEPY_AFTER))
        min_gap = float(config.PROACTIVE_MIN_GAP)
        max_gap = max(min_gap + 5.0, float(config.PROACTIVE_MAX_GAP))
        waiting = min(4.0, max(1.0, curious * 0.4))
        streak = int(getattr(config, "PROACTIVE_QUIET_AFTER_STREAK", 6))
        q_rest = float(getattr(config, "PROACTIVE_QUIET_REST_SECONDS", 150.0))
        return cls(
            curious_after=curious,
            playful_after=playful,
            sleepy_after=sleepy,
            min_gap=min_gap,
            max_gap=max_gap,
            waiting_after=waiting,
            enabled=bool(config.PROACTIVE_ENABLED_DEFAULT) and level != "OFF",
            frequency_level=level,
            streak_limit=streak,
            quiet_rest_seconds=q_rest,
        )



_LINE_BANK: tuple[dict, ...] = (
    dict(
        category="daily_life",
        style="open_topic",
        states=("WAITING",),
        tone="cheerful",
        reply="Mình ngồi đây thôi, lúc nào muốn tán gẫu cứ gọi mình nhé.",
        emotion="vui",
        action="nhun_nhay",
        intensity=0.52,
    ),
    dict(
        category="daily_life",
        style="call_out",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Nãy giờ bạn đi đâu thế, mình ngồi đợi hơi lâu rồi đấy.",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.66,
    ),
    dict(
        category="playful_fun",
        style="call_out",
        states=("CURIOUS", "PLAYFUL"),
        tone="tease",
        reply="Này, bạn biến đi đâu mất tiêu rồi thế?",
        emotion="tinh_nghich",
        action="nhin_quanh",
        intensity=0.68,
    ),
    dict(
        category="daily_life",
        style="call_out",
        states=("CURIOUS",),
        tone="cheerful",
        reply="Có chuyện nhỏ này hay lắm, kể bạn nghe nhé?",
        emotion="vui",
        action="nhay_mat",
        intensity=0.65,
    ),
    dict(
        category="playful_fun",
        style="playful_tease",
        states=("PLAYFUL",),
        tone="tease",
        reply="Ủa, đang nói chuyện vui mà bạn lặn mất tăm rồi à?",
        emotion="tinh_nghich",
        action="le_luoi",
        intensity=0.72,
    ),
    dict(
        category="playful_fun",
        style="playful_tease",
        states=("PLAYFUL",),
        tone="tease",
        reply="Hừm, hình như mình đang bị cho ra rìa thì phải. Phồng má giận nhẹ 3 giây đó nha!",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.72,
    ),
    dict(
        category="playful_fun",
        style="playful_tease",
        states=("PLAYFUL",),
        tone="tease",
        reply="Bạn im lâu quá, mình đang nghĩ trò mới để trêu bạn nè.",
        emotion="tinh_nghich",
        action="le_luoi",
        intensity=0.70,
    ),
    dict(
        category="playful_fun",
        style="playful_tease",
        states=("CURIOUS", "PLAYFUL"),
        tone="tease",
        reply="Đố bạn đoán xem mình đang nghĩ gì! Đoán sai là phải kể mình nghe một chuyện vui đấy.",
        emotion="tinh_nghich",
        action="nhay_mat",
        intensity=0.70,
    ),
    dict(
        category="daily_life",
        style="coy_affection",
        states=("CURIOUS", "PLAYFUL"),
        tone="coy",
        reply="Nói chuyện với mình một chút đi, im ắng quá à.",
        emotion="lam_nung",
        action="lam_nung",
        intensity=0.66,
    ),
    dict(
        category="daily_life",
        style="coy_affection",
        states=("PLAYFUL",),
        tone="coy",
        reply="Bạn im lặng lâu quá rồi đó. Khen mình một câu cho vui không khí đi!",
        emotion="lam_nung",
        action="lam_nung",
        intensity=0.68,
    ),
    dict(
        category="daily_life",
        style="coy_affection",
        states=("PLAYFUL",),
        tone="coy",
        reply="Đoán xem mình đang dỗi hay đang làm nũng? Gợi ý nhỏ: là cái thứ hai đó.",
        emotion="tinh_nghich",
        action="ngai_ngung",
        intensity=0.66,
    ),
    dict(
        category="daily_life",
        style="coy_affection",
        states=("PLAYFUL",),
        tone="coy",
        reply="Mình vừa nghĩ ra chuyện này khá vui, muốn kể bạn nghe ghê.",
        emotion="nho_nho",
        action="tha_tim",
        intensity=0.64,
    ),
    dict(
        category="daily_life",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Nếu được ăn ngay một món lúc này, bạn sẽ chọn món gì?",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.64,
    ),
    dict(
        category="daily_life",
        style="open_topic",
        states=("CURIOUS",),
        tone="care",
        reply="Nãy giờ bạn có uống ngụm nước nào chưa đó?",
        emotion="quan_tam",
        action="nghieng_dau",
        intensity=0.58,
    ),
    dict(
        category="daily_life",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Câu hỏi nghiêm túc nè: sáng ngủ dậy bạn thuộc team ăn mặn hay team ăn ngọt?",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.62,
    ),
    dict(
        category="daily_life",
        style="open_topic",
        states=("CURIOUS",),
        tone="cheerful",
        reply="Hôm nay của bạn có chuyện gì nhỏ nhỏ mà làm bạn thấy dễ chịu không?",
        emotion="vui",
        action="cuoi",
        intensity=0.60,
    ),
    dict(
        category="entertainment",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Dạo này có bộ phim, bài hát hay trò chơi nào đang làm bạn mê mẩn không?",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.62,
    ),
    dict(
        category="entertainment",
        style="open_topic",
        states=("PLAYFUL",),
        tone="cheerful",
        reply="Nếu được sống thử một ngày trong thế giới của một bộ phim hoạt hình, bạn chọn bộ nào?",
        emotion="hao_hung",
        action="nhun_nhay",
        intensity=0.70,
    ),
    dict(
        category="entertainment",
        style="mini_story",
        states=("CURIOUS", "PLAYFUL"),
        tone="cheerful",
        reply="Tự nhiên mình nhớ mấy cảnh phim mà nhân vật chính vừa nói 'mọi chuyện ổn rồi' là y như rằng có biến liền.",
        emotion="tinh_nghich",
        action="cuoi",
        intensity=0.66,
    ),
    dict(
        category="curiosity_discovery",
        style="mini_story",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="À, bạn có biết bạch tuộc có tới ba trái tim không? Mình cứ nghĩ mãi không biết lúc nó hồi hộp thì nhịp đập nghe ra sao.",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.66,
    ),
    dict(
        category="curiosity_discovery",
        style="mini_story",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Mình vừa nghĩ một chuyện hơi lạ: không biết mèo thích chui vào thùng carton vì nó ấm hay vì nó thích cảm giác làm chủ pháo đài nhỏ nhỉ?",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.64,
    ),
    dict(
        category="curiosity_discovery",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="curious",
        reply="Nếu tự nhiên ngày mai trời chỉ có mùa thu suốt cả năm, bạn thấy thích hay sẽ nhớ mùa hè?",
        emotion="to_mo",
        action="nhin_quanh",
        intensity=0.64,
    ),
    dict(
        category="curiosity_discovery",
        style="mini_story",
        states=("PLAYFUL",),
        tone="cheerful",
        reply="Này, có một sự thật thú vị là mật ong gần như không bao giờ hỏng. Mình nghe xong chỉ thắc mắc ai là người đầu tiên dám thử hũ mật ong nghìn năm tuổi!",
        emotion="ngac_nhien",
        action="nghieng_to_mo",
        intensity=0.68,
    ),
    dict(
        category="hobbies_experiences",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="cheerful",
        reply="À, bạn thích đi biển nghe sóng vỗ hay lên núi hít gió mát hơn?",
        emotion="hao_hung",
        action="nhin_quanh",
        intensity=0.68,
    ),
    dict(
        category="hobbies_experiences",
        style="open_topic",
        states=("CURIOUS",),
        tone="curious",
        reply="Dạo này bạn đang mê nhất trò gì hay món gì? Kể mình nghe với.",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.62,
    ),
    dict(
        category="hobbies_experiences",
        style="open_topic",
        states=("PLAYFUL",),
        tone="cheerful",
        reply="Giữa chó năng động hay mèo sang chảnh, bạn nghiêng về phe nào hơn?",
        emotion="vui",
        action="cuoi",
        intensity=0.64,
    ),
    dict(
        category="playful_fun",
        style="open_topic",
        states=("PLAYFUL",),
        tone="cheerful",
        reply="Nếu bạn hóa thành một món ăn trong một ngày, bạn nghĩ mình hợp với món nào nhất?",
        emotion="tinh_nghich",
        action="cuoi_to",
        intensity=0.70,
    ),
    dict(
        category="playful_fun",
        style="mini_story",
        states=("PLAYFUL",),
        tone="tease",
        reply="Đố vui nè: cái gì càng lấy đi thì nó lại càng lớn lên?",
        emotion="tinh_nghich",
        action="le_luoi",
        intensity=0.72,
    ),
    dict(
        category="playful_fun",
        style="mini_story",
        states=("PLAYFUL",),
        tone="cheerful",
        reply="Nghe chuyện siêu ngắn nè: có một chú vịt quyết tâm sang đường... rồi tới giữa đường nó kêu 'quạc' một tiếng đầy tự tin. Hết chuyện!",
        emotion="tinh_nghich",
        action="cuoi_to",
        intensity=0.70,
    ),
    dict(
        category="playful_fun",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="tease",
        reply="Tranh luận vui nè: bánh mì kẹp nên giòn rụm hay mềm nhẹ mới là chân ái? Mình bỏ phiếu cho vỏ giòn đó!",
        emotion="tu_tin",
        action="tu_tin",
        intensity=0.68,
    ),
    dict(
        category="playful_fun",
        style="open_topic",
        states=("PLAYFUL",),
        tone="coy",
        reply="Tự nhiên mình muốn hỏi một câu hơi ngớ ngẩn... nếu có siêu năng lực nói chuyện với đồ vật, bạn sẽ hỏi cái gì đầu tiên?",
        emotion="ngai_ngung",
        action="cui_ngai",
        intensity=0.66,
    ),
    dict(
        category="personal_chat",
        style="open_topic",
        states=("CURIOUS", "PLAYFUL"),
        tone="care",
        reply="Hồi nãy bạn kể chuyện làm mình tò mò ghê, kể thêm chút nữa đi?",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.64,
    ),
    dict(
        category="personal_chat",
        style="open_topic",
        states=("CURIOUS",),
        tone="care",
        reply="Chuyện lúc nãy nghe cuốn ghê, sau đó diễn biến thế nào nữa bạn?",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.64,
    ),
    dict(
        category="sleepy",
        style="coy_affection",
        states=("SLEEPY",),
        tone="sleepy",
        reply="A... mình hơi buồn ngủ rồi. Bạn vẫn còn thức à?",
        emotion="buon_ngu",
        action="ngap",
        intensity=0.55,
    ),
    dict(
        category="sleepy",
        style="open_topic",
        states=("SLEEPY",),
        tone="sleepy",
        reply="Mình lim dim một chút nhé... lúc nào rảnh lại tán gẫu tiếp.",
        emotion="buon_ngu",
        action="ngap",
        intensity=0.50,
    ),
    dict(
        category="sleepy",
        style="open_topic",
        states=("SLEEPY",),
        tone="care",
        reply="Khá muộn rồi đó, nhớ nghỉ ngơi sớm cho đỡ mệt nhé.",
        emotion="quan_tam",
        action="ngap",
        intensity=0.50,
    ),
    dict(
        category="sleepy",
        style="coy_affection",
        states=("SLEEPY",),
        tone="sleepy",
        reply="Mình ngủ gật chút xíu thôi... có gì cứ gọi là mình tỉnh liền.",
        emotion="buon_ngu",
        action="ngap",
        intensity=0.48,
    ),
)

_MOOD_TONES: dict[str, tuple[str, ...]] = {
    "curious": ("curious",),
    "to_mo": ("curious", "care"),
    "playful": ("tease", "cheerful"),
    "tinh_nghich": ("tease", "cheerful"),
    "shy": ("coy", "care"),
    "ngai_ngung": ("coy", "tease"),
    "coy": ("coy", "cheerful"),
    "lam_nung": ("coy", "care"),
    "missing": ("coy", "care"),
    "nho_nho": ("coy", "care"),
    "happy": ("cheerful", "curious"),
    "vui": ("cheerful", "curious"),
    "hao_hung": ("cheerful", "curious"),
    "vui_mung": ("cheerful", "curious"),
    "caring": ("care",),
    "quan_tam": ("care",),
    "sleepy": ("sleepy", "care"),
    "buon_ngu": ("sleepy", "care"),
}

_RETURN_GREETINGS: tuple[CompanionReply, ...] = (
    CompanionReply(
        reply="Ơ, bạn quay lại rồi à!",
        emotion="vui_mung",
        action="wake_up",
        intensity=0.82,
    ),
    CompanionReply(
        reply="Cuối cùng cũng xuất hiện! Nãy giờ bạn đi đâu thế?",
        emotion="tinh_nghich",
        action="wake_up",
        intensity=0.8,
    ),
    CompanionReply(
        reply="Bạn về rồi! Mình vừa ngồi đợi một lúc.",
        emotion="hao_hung",
        action="wake_up",
        intensity=0.8,
    ),
    CompanionReply(
        reply="A, bạn quay lại rồi! Mình tưởng bạn bận cả buổi chứ.",
        emotion="tinh_nghich",
        action="vui_mung",
        intensity=0.82,
    ),
    CompanionReply(
        reply="Mừng quá, bạn quay lại rồi!",
        emotion="nho_nho",
        action="tha_tim",
        intensity=0.78,
    ),
    CompanionReply(
        reply="Mình vừa lim dim một chút, thấy bạn là tỉnh liền.",
        emotion="vui",
        action="wake_up",
        intensity=0.76,
    ),
)

_RETURN_GREETINGS_LONG: tuple[CompanionReply, ...] = (
    CompanionReply(
        reply="Lâu rồi mới thấy bạn quay lại! Dạo này ổn chứ?",
        emotion="nho_nho",
        action="tha_tim",
        intensity=0.8,
    ),
    CompanionReply(
        reply="Ơ, cuối cùng bạn cũng quay lại rồi!",
        emotion="hao_hung",
        action="wake_up",
        intensity=0.84,
    ),
    CompanionReply(
        reply="Mình vừa định ngủ tiếp thì bạn xuất hiện, đúng lúc ghê.",
        emotion="tinh_nghich",
        action="wake_up",
        intensity=0.82,
    ),
)

_PAUSE_CUES = (
    "dung lam phien",
    "dung noi nua",
    "dung bat chuyen",
    "dung hoi nua",
    "tam dung chu dong",
    "tam dung tro chuyen chu dong",
    "im lang di",
    "de yen minh",
    "khong can noi",
    "khong muon noi chuyen",
    "minh can yen tinh",
    "hay im lang",
)
_RESUME_CUES = (
    "tiep tuc chu dong",
    "bat chu dong lai",
    "cu bat chuyen di",
    "bat lai tro chuyen chu dong",
)


def detect_pause_command(text: str) -> str | None:
    """Trả ``'pause'`` / ``'resume'`` nếu người dùng yêu cầu rõ ràng."""
    folded = _fold(text)
    if not folded:
        return None
    if any(cue in folded for cue in _RESUME_CUES):
        return "resume"
    if any(cue in folded for cue in _PAUSE_CUES):
        return "pause"
    return None


class ProactiveEngine:
    """Chọn thời điểm, trạng thái và câu thoại chủ động.

    Không có timer riêng: ứng dụng gọi ``should_emit`` theo nhịp timer nhẹ.
    """

    def __init__(
        self,
        settings: ProactiveSettings | None = None,
        *,
        rng: random.Random | None = None,
        clock=time.monotonic,
        now_dt_fn=datetime.now,
        persist: bool = True,
        db_path=None,
    ) -> None:
        self.settings = settings or ProactiveSettings.from_config()
        self._rng = rng or random.Random()
        self._clock = clock
        self._now_dt_fn = now_dt_fn
        self._persist = bool(persist)
        self._db_path = db_path
        self._paused = False
        self._recent_categories: list[str] = []
        self._recent_styles: list[str] = []
        self._recent_texts: list[str] = []
        self._emit_timestamps: list[float] = []
        self._notified_keys: set[str] = set()
        self._followed_up_topics: set[str] = set()
        self._idle_emit_count: int = 0
        self._quiet_until: float = 0.0
        self._last_wake_greeting = float("-inf")
        self._last_emit = float("-inf")
        now = self._clock()
        self._next_due = now + self._initial_delay()
        if self._persist:
            self._load_history()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def enabled(self) -> bool:
        return bool(self.settings.enabled)

    def set_enabled(self, enabled: bool) -> None:
        self.configure(enabled=bool(enabled))

    def configure(
        self,
        *,
        enabled: bool | None = None,
        return_greeting_enabled: bool | None = None,
        min_gap: float | None = None,
        max_gap: float | None = None,
        quiet_hours_enabled: bool | None = None,
        quiet_hours_start: int | str | None = None,
        quiet_hours_end: int | str | None = None,
        max_per_hour: int | None = None,
        sleepy_after: float | None = None,
        frequency_level: str | None = None,
    ) -> None:
        """Cập nhật động cấu hình proactive từ Settings mà không tạo engine mới."""
        s = self.settings
        new_level = s.frequency_level
        if frequency_level is not None:
            cand = str(frequency_level).strip().upper()
            if cand in ATTENTION_LEVELS:
                new_level = cand
        sched = ATTENTION_SCHEDULES.get(new_level, ATTENTION_SCHEDULES["HIGH"])
        new_enabled = bool(enabled) if enabled is not None else s.enabled
        if new_level == "OFF":
            new_enabled = False
        new_min = max(10.0, float(min_gap)) if min_gap is not None else s.min_gap
        if max_gap is not None:
            new_max = max(new_min + 5.0, float(max_gap))
        else:
            new_max = max(new_min + 5.0, s.max_gap)
        new_sleepy = (
            max(s.playful_after + 10.0, float(sleepy_after))
            if sleepy_after is not None
            else s.sleepy_after
        )
        new_curious = s.curious_after
        if frequency_level is not None and new_level != "OFF":
            new_curious = float(sched["first"][0])
        self.settings = ProactiveSettings(
            curious_after=new_curious,
            playful_after=max(new_curious + 10.0, s.playful_after),
            sleepy_after=max(new_curious + 40.0, new_sleepy),
            min_gap=new_min,
            max_gap=new_max,
            wake_greeting_cooldown=s.wake_greeting_cooldown,
            waiting_after=min(4.0, max(1.0, new_curious * 0.4)),
            enabled=new_enabled,
            return_greeting_enabled=(
                bool(return_greeting_enabled)
                if return_greeting_enabled is not None
                else s.return_greeting_enabled
            ),
            quiet_hours_enabled=(
                bool(quiet_hours_enabled)
                if quiet_hours_enabled is not None
                else s.quiet_hours_enabled
            ),
            quiet_hours_start=(
                quiet_hours_start
                if quiet_hours_start is not None
                else s.quiet_hours_start
            ),
            quiet_hours_end=(
                quiet_hours_end
                if quiet_hours_end is not None
                else s.quiet_hours_end
            ),
            max_per_hour=(
                max(0, int(max_per_hour))
                if max_per_hour is not None
                else s.max_per_hour
            ),
            frequency_level=new_level,
            streak_limit=int(sched["streak_limit"]),
            quiet_rest_seconds=float(sched["quiet_rest"][0]),
        )

    def is_quiet_hours(self, dt: datetime | None = None) -> bool:
        """True nếu thời điểm hiện tại nằm trong khung giờ yên tĩnh đã cấu hình."""
        if not self.settings.quiet_hours_enabled:
            return False
        from . import scheduler

        now_dt = dt if dt is not None else self._now_dt_fn()
        return scheduler.is_quiet_hours(
            now_dt,
            start=self.settings.quiet_hours_start,
            end=self.settings.quiet_hours_end,
            enabled=True,
        )

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        self._next_due = self._clock() + self._gap(ProactiveState.CURIOUS)

    def state_for(self, idle_seconds: float) -> ProactiveState:
        idle = max(0.0, float(idle_seconds or 0.0))
        if idle >= self.settings.sleepy_after:
            return ProactiveState.SLEEPY
        if idle >= self.settings.playful_after:
            return ProactiveState.PLAYFUL
        if idle >= self.settings.curious_after:
            return ProactiveState.CURIOUS
        return ProactiveState.ACTIVE

    def state_for_ui(self, idle_seconds: float) -> ProactiveState:
        """Như ``state_for`` nhưng thêm WAITING cho giao diện.

        WAITING = người dùng vừa ngừng tương tác nhưng chưa đủ lâu để bắt
        chuyện. Berry chỉ chú ý nhẹ, không nói. Tách khỏi ``state_for`` để
        không phá API cũ (và các bài kiểm thử hiện có).
        """
        idle = max(0.0, float(idle_seconds or 0.0))
        state = self.state_for(idle)
        if state == ProactiveState.ACTIVE and idle >= self.settings.waiting_after:
            return ProactiveState.WAITING
        return state

    def _schedule(self) -> dict:
        level = str(getattr(self.settings, "frequency_level", "HIGH")).upper()
        return ATTENTION_SCHEDULES.get(level, ATTENTION_SCHEDULES["HIGH"])

    def _initial_delay(self) -> float:
        """Thời gian chờ lần chủ động đầu tiên (HIGH: 10–15s, giữ tương thích curious_after)."""
        curious = max(1.0, float(self.settings.curious_after))
        low, high = self._schedule()["first"]
        if curious != float(low):
            return curious
        return self._rng.uniform(low, high)

    def attention_state(self, idle_seconds: float, now: float | None = None) -> AttentionState:
        """Trả về trạng thái Attention System hiện tại."""
        now = self._clock() if now is None else now
        if not self.settings.enabled or self._paused or self.settings.frequency_level == "OFF":
            return AttentionState.QUIET
        if now < self._quiet_until:
            return AttentionState.QUIET
        idle = max(0.0, float(idle_seconds or 0.0))
        if idle < self.settings.waiting_after:
            return AttentionState.ACTIVE_CONVERSATION
        if idle < self.settings.curious_after:
            return AttentionState.WAITING_FOR_ATTENTION
        return AttentionState.SEEKING_ATTENTION

    def _gap(self, state: ProactiveState | str | None = None) -> float:
        """Khoảng nghỉ trước lần chủ động kế tiếp theo bậc tần suất Attention System.

        Mức HIGH (mặc định):
        - Lần 1: 10–15s (qua ``_initial_delay``)
        - Lần 2: 15–20s
        - Lần 3: 20–30s
        - Lần 4+: 25–40s
        - Ở trạng thái SLEEPY: giãn rộng hơn để không làm phiền khi vắng lâu.
        """
        sched = self._schedule()
        steps = sched["steps"]
        step_idx = max(0, min(len(steps) - 1, self._idle_emit_count - 1))
        low, high = steps[step_idx]
        low = max(float(low), float(self.settings.min_gap))
        high = max(float(high), low + 5.0)
        state_name = (
            state.value if isinstance(state, ProactiveState) else str(state or "").upper()
        )
        if state_name == ProactiveState.SLEEPY.value:
            low *= 1.8
            high *= 2.4
        return self._rng.uniform(low, high)

    def note_activity(self, now: float | None = None) -> None:
        """Người dùng vừa tương tác: dừng chuỗi chủ động, thoát QUIET và đặt lại nhịp."""
        now = self._clock() if now is None else now
        self._idle_emit_count = 0
        self._quiet_until = 0.0
        self._next_due = now + max(1.0, float(self.settings.curious_after))

    def should_emit(
        self,
        now: float | None = None,
        idle_seconds: float = 0.0,
        *,
        dt: datetime | None = None,
    ) -> bool:
        now = self._clock() if now is None else now
        if not self.settings.enabled or self._paused or self.settings.frequency_level == "OFF":
            return False
        if self.is_quiet_hours(dt):
            return False
        if now < self._quiet_until:
            return False
        state = self.state_for(idle_seconds)
        if state in (ProactiveState.ACTIVE, ProactiveState.WAITING):
            return False
        if (now - self._last_emit) < self.settings.min_gap:
            return False
        if self.settings.max_per_hour > 0:
            cutoff = now - 3600.0
            self._emit_timestamps = [ts for ts in self._emit_timestamps if ts >= cutoff]
            if len(self._emit_timestamps) >= self.settings.max_per_hour:
                return False
        return now >= self._next_due

    def mark_emitted(
        self,
        reply: CompanionReply,
        now: float | None = None,
        state: ProactiveState | str | None = None,
    ) -> None:
        now = self._clock() if now is None else now
        self._last_emit = now
        self._idle_emit_count += 1
        self._emit_timestamps.append(now)
        if len(self._emit_timestamps) > 64:
            del self._emit_timestamps[:-64]
        if state is None and reply.emotion == "buon_ngu":
            state = ProactiveState.SLEEPY

        streak_limit = max(0, int(self.settings.streak_limit))
        if streak_limit > 0 and self._idle_emit_count >= streak_limit:
            q_low, q_high = self._schedule()["quiet_rest"]
            rest = self._rng.uniform(q_low, q_high)
            self._quiet_until = now + rest
            self._next_due = self._quiet_until
            self._idle_emit_count = 0
        else:
            self._next_due = now + self._gap(state)

        category = reply.topic or "daily_life"
        self._remember(category, reply.reply)
        self._persist_line(category, reply.reply)

    def select_next_topic_and_style(
        self,
        *,
        has_recent_topic: bool = False,
    ) -> tuple[str, str, int]:
        """Chọn cặp ``(topic_group, attention_style, attempt_number)`` tránh lặp gần đây."""
        topics = [
            key
            for key in EVERYDAY_TOPIC_GROUPS
            if key != "personal_chat" or has_recent_topic
        ]
        recent_cats = set(self._recent_categories[-3:])
        avail_topics = [t for t in topics if t not in recent_cats] or topics
        topic = self._rng.choice(avail_topics)

        styles = list(ATTENTION_STYLES.keys())
        recent_styles = set(self._recent_styles[-2:])
        avail_styles = [st for st in styles if st not in recent_styles] or styles
        style = self._rng.choice(avail_styles)
        self._recent_styles.append(style)
        del self._recent_styles[:-12]
        return topic, style, self._idle_emit_count + 1

    def return_greeting(
        self,
        idle_seconds: float,
        now: float | None = None,
        *,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Lời chào khi người dùng quay lại sau thời gian dài, có cooldown."""
        now = self._clock() if now is None else now
        if (
            not self.settings.enabled
            or not self.settings.return_greeting_enabled
            or self._paused
        ):
            return None
        if self.is_quiet_hours(dt):
            return None
        if idle_seconds < self.settings.playful_after:
            return None
        if (now - self._last_wake_greeting) < self.settings.wake_greeting_cooldown:
            return None
        self._last_wake_greeting = now
        pool = (
            _RETURN_GREETINGS_LONG
            if idle_seconds >= self.settings.sleepy_after
            else _RETURN_GREETINGS
        )
        picked = self._rng.choice(pool)
        adapted = config.adapt_legacy_vietnamese(picked.reply)
        if adapted == picked.reply:
            return picked
        return CompanionReply(
            reply=adapted,
            emotion=picked.emotion,
            action=picked.action,
            intensity=picked.intensity,
            topic=picked.topic,
        )

    def task_completed_reply(
        self,
        task_title: str | None = None,
        *,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Lời khen ngắn khi người dùng hoàn thành một công việc/nhắc lịch."""
        if not self.settings.enabled or self._paused or self.is_quiet_hours(dt):
            return None
        title = (task_title or "").strip()
        if title:
            text = f"Xong việc \"{title}\" rồi! Giỏi quá, nghỉ tay chút nha."
        else:
            text = "Hoàn thành xong một việc rồi! Giỏi lắm, nhớ nghỉ ngơi chút nhé."
        return CompanionReply(
            reply=text,
            emotion="vui",
            action="celebrate",
            intensity=0.72,
            topic="task_done",
        )

    def upcoming_event_reply(
        self,
        event: dict,
        *,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Tạo câu nhắc ngắn từ sự kiện SQLite thực tế (không tự bịa lịch)."""
        if not self.settings.enabled or self._paused or self.is_quiet_hours(dt):
            return None
        if not isinstance(event, dict):
            return None
        title = str(event.get("title") or "").strip()
        ev_time = str(event.get("time") or "").strip()
        if not title:
            return None
        when = f" lúc {ev_time}" if ev_time else ""
        return CompanionReply(
            reply=config.adapt_legacy_vietnamese(
                f"Sắp tới có lịch \"{title}\"{when} nha, bạn chuẩn bị nhé."
            ),
            emotion="nhac_nho",
            action="nhay_mat",
            intensity=0.65,
            topic="schedule_event",
        )

    def unfinished_task_reply(
        self,
        task: dict,
        *,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Nhắc/đề xuất tiếp tục nhiệm vụ còn dang dở từ SQLite Task Memory."""
        if not self.settings.enabled or self._paused or self.is_quiet_hours(dt):
            return None
        if not isinstance(task, dict):
            return None
        content = str(task.get("content") or "").strip()
        if not content:
            return None
        dedup_key = f"task:{task.get('id') or _fold(content)}"
        if dedup_key in self._notified_keys:
            return None
        self._notified_keys.add(dedup_key)
        return CompanionReply(
            reply=config.adapt_legacy_vietnamese(
                f"Bạn còn việc \"{content[:120]}\" đang mở nè, muốn làm tiếp cùng Berry không?"
            ),
            emotion="to_mo",
            action="nghieng_dau",
            intensity=0.62,
            topic="unfinished_task",
        )

    def project_progress_reply(
        self,
        project: dict,
        *,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Hỏi thăm tiến độ dự án thật đã lưu trong SQLite Memory."""
        if not self.settings.enabled or self._paused or self.is_quiet_hours(dt):
            return None
        if not isinstance(project, dict):
            return None
        content = str(project.get("content") or "").strip()
        if not content:
            return None
        dedup_key = f"project:{project.get('id') or _fold(content)}"
        if dedup_key in self._notified_keys:
            return None
        self._notified_keys.add(dedup_key)
        return CompanionReply(
            reply=config.adapt_legacy_vietnamese(
                f"Tiến độ \"{content[:120]}\" tới đâu rồi? Nếu cần gỡ vướng cứ gọi Berry nhé."
            ),
            emotion="quan_tam",
            action="nghieng_dau",
            intensity=0.60,
            topic="project_progress",
        )

    def pick_real_data_proactive(
        self,
        *,
        events: list[dict] | None = None,
        tasks: list[dict] | None = None,
        projects: list[dict] | None = None,
        now: float | None = None,
        idle_seconds: float = 0.0,
        dt: datetime | None = None,
    ) -> CompanionReply | None:
        """Chọn một tương tác chủ động dựa hoàn toàn trên dữ liệu thật từ SQLite.

        Tôn trọng đầy đủ cooldown, quiet hours, giới hạn số lần/giờ và chống lặp.
        """
        if not self.should_emit(now=now, idle_seconds=idle_seconds, dt=dt):
            return None
        for ev in events or ():
            if not isinstance(ev, dict):
                continue
            dedup_key = f"event:{ev.get('id') or _fold(str(ev.get('title') or ''))}"
            if dedup_key in self._notified_keys:
                continue
            reply = self.upcoming_event_reply(ev, dt=dt)
            if reply is not None:
                self._notified_keys.add(dedup_key)
                return reply
        for task in tasks or ():
            reply = self.unfinished_task_reply(task, dt=dt)
            if reply is not None:
                return reply
        for proj in projects or ():
            reply = self.project_progress_reply(proj, dt=dt)
            if reply is not None:
                return reply
        return None

    def _pick_contextual_followup(
        self,
        state: ProactiveState,
        recent_history: list[dict] | None,
    ) -> CompanionReply | None:
        """Sinh câu nối tiếp theo ngữ cảnh gần nhất bằng Python thuần (0 GPU/LLM).

        Không lặp lại câu hỏi cho cùng một tin nhắn người dùng; khi chủ đề đã
        được hỏi tiếp thì trả None để chuyển sang chủ đề mới tự nhiên.
        """
        if state == ProactiveState.SLEEPY or not recent_history:
            return None
        last_user = ""
        for item in reversed(recent_history):
            if isinstance(item, dict) and item.get("role") == "user":
                last_user = str(item.get("content") or "").strip()
                if last_user:
                    break
        if not last_user or len(last_user) < 4:
            return None

        folded = _fold(last_user)
        dedup_key = f"ctx:{folded[:64]}"
        if dedup_key in self._followed_up_topics:
            return None

        topic_rules: tuple[tuple[tuple[str, ...], str, str, str, str, float], ...] = (
            (
                ("python", "code", "bug", "loi", "pyside", "ham", "class", "c++", "java"),
                "context_coding",
                "Đoạn code lúc nãy chạy mượt chưa bạn? Nếu vẫn còn bug cứng đầu thì đưa Berry soi phụ cho!",
                "to_mo",
                "nghieng_to_mo",
                0.68,
            ),
            (
                ("sql", "sqlite", "database", "bang", "query", "du lieu"),
                "context_sql",
                "Truy vấn dữ liệu hồi nãy ổn chưa? Hay bạn đang tối ưu thêm bảng nào nữa đó?",
                "to_mo",
                "nghieng_dau",
                0.64,
            ),
            (
                ("hoc", "bai tap", "on tap", "tai lieu", "thi cu", "ky thi", "mon hoc"),
                "context_study",
                "Phần bài lúc nãy bạn nắm chắc chưa? Hay để Berry đố nhanh một câu kiểm tra nhé!",
                "tinh_nghich",
                "nhay_mat",
                0.68,
            ),
            (
                ("du an", "project", "berry", "giao dien", "ui", "hieu nang"),
                "context_project",
                "Dự án bạn đang làm tới bước nào rồi? Berry tò mò kết quả ghê luôn á!",
                "hao_hung",
                "nhun_nhay",
                0.70,
            ),
            (
                ("met", "buon ngu", "ap luc", "stress", "dau dau"),
                "context_care",
                "Lúc nãy bạn bảo hơi mệt, giờ đã đỡ hơn chút nào chưa? Nhớ uống ngụm nước rồi thả lỏng vai nha.",
                "quan_tam",
                "nghieng_dau",
                0.62,
            ),
            (
                ("game", "phim", "nhac", "an", "ca phe", "di choi"),
                "context_leisure",
                "Chuyện giải trí lúc nãy nghe thú vị ghê, bạn còn đang tiếp tục không hay đổi kèo rồi?",
                "vui",
                "cuoi",
                0.66,
            ),
        )
        for keywords, category, reply_text, emotion, action, intensity in topic_rules:
            # RC-1: khớp theo TỪ nguyên vẹn, không so chuỗi con, để 'thi' không
            # khớp trong 'thich', 'mon' không khớp trong 'món ăn' v.v.
            if any(
                re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", folded)
                for kw in keywords
            ):
                if reply_text in self._recent_texts[-12:]:
                    return None
                self._followed_up_topics.add(dedup_key)
                if len(self._followed_up_topics) > 48:
                    self._followed_up_topics.clear()
                    self._followed_up_topics.add(dedup_key)
                return CompanionReply(
                    reply=reply_text,
                    emotion=emotion,
                    action=action,
                    intensity=intensity,
                    topic=category,
                )
        return None

    def pick_line(
        self,
        state: ProactiveState,
        *,
        has_recent_topic: bool = False,
        mood_label: str | None = None,
        idle_seconds: float = 0.0,
        recent_history: list[dict] | None = None,
    ) -> CompanionReply:
        """Chọn câu phù hợp trạng thái, ngữ cảnh gần nhất, tâm trạng và tránh lặp."""
        contextual = self._pick_contextual_followup(state, recent_history)
        if contextual is not None:
            return contextual

        state_name = (
            state.value if isinstance(state, ProactiveState) else str(state).upper()
        )
        candidates = [line for line in _LINE_BANK if state_name in line["states"]]
        if not candidates:
            candidates = list(_LINE_BANK)

        preferred = _MOOD_TONES.get(str(mood_label or ""))
        if preferred:
            mood_pool = [line for line in candidates if line.get("tone") in preferred]
            if mood_pool and self._rng.random() < 0.72:
                candidates = mood_pool

        recent_cats = set(self._recent_categories[-3:])
        recent_styles = set(self._recent_styles[-2:])
        recent_texts = set(self._recent_texts[-12:])

        def allowed(line: dict, *, check_cat: bool, check_style: bool, check_text: bool) -> bool:
            if check_text and line["reply"] in recent_texts:
                return False
            if check_cat and line["category"] in recent_cats:
                return False
            if check_style and line.get("style") and line.get("style") in recent_styles:
                return False
            if line["category"] in ("memory", "personal_chat") and not has_recent_topic:
                return False
            return True

        pool = [
            line
            for line in candidates
            if allowed(line, check_cat=True, check_style=True, check_text=True)
        ]
        if not pool:
            pool = [
                line
                for line in candidates
                if allowed(line, check_cat=True, check_style=False, check_text=True)
            ]
        if not pool:
            pool = [
                line
                for line in candidates
                if allowed(line, check_cat=False, check_style=False, check_text=True)
            ]
        if not pool:
            pool = [
                line
                for line in candidates
                if allowed(line, check_cat=False, check_style=False, check_text=False)
            ]
        line = self._rng.choice(pool)
        if line.get("style"):
            self._recent_styles.append(str(line["style"]))
            del self._recent_styles[:-12]
        return CompanionReply(
            reply=config.adapt_legacy_vietnamese(line["reply"]),
            emotion=line["emotion"],
            action=line["action"],
            intensity=line["intensity"],
            topic=line["category"],
        )

    def _remember(self, category: str, text: str) -> None:
        self._recent_categories.append(category)
        self._recent_texts.append(text)
        del self._recent_categories[:-20]
        del self._recent_texts[:-30]

    def _db_target(self):
        from pathlib import Path

        return Path(self._db_path) if self._db_path else None

    def _connect(self):
        return db.connect(self._db_target())

    def _load_history(self) -> None:
        try:
            with db.write_transaction(self._db_target()) as conn:
                conn.execute(_SCHEMA)
                rows = conn.execute(
                    "SELECT topic, content FROM proactive_history "
                    "ORDER BY id DESC LIMIT 30"
                ).fetchall()
            self._schema_ready = True
            for row in reversed(rows):
                self._recent_categories.append(str(row[0] or "general"))
                self._recent_texts.append(str(row[1] or ""))
            del self._recent_categories[:-20]
            del self._recent_texts[:-30]
        except Exception:
            log.debug("Không nạp được lịch sử proactive", exc_info=True)

    def _persist_line(self, category: str, text: str) -> None:
        if not self._persist:
            return
        try:
            import sqlite3

            now_iso = datetime.now().isoformat(timespec="seconds")
            for attempt in range(2):
                try:
                    with db.write_transaction(self._db_target()) as conn:
                        if not getattr(self, "_schema_ready", False) or attempt > 0:
                            conn.execute(_SCHEMA)
                            self._schema_ready = True
                        conn.execute(
                            "INSERT INTO proactive_history(topic, content, created_at) "
                            "VALUES (?, ?, ?)",
                            (category, text, now_iso),
                        )
                        conn.execute(
                            "DELETE FROM proactive_history WHERE id NOT IN ("
                            "SELECT id FROM proactive_history ORDER BY id DESC LIMIT 100)"
                        )
                    break
                except sqlite3.OperationalError:
                    if attempt == 0:
                        self._schema_ready = False
                        continue
                    raise
        except Exception:
            log.debug("Không lưu được proactive history", exc_info=True)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS proactive_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT DEFAULT 'general',
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Idle Pout & Auto-Hide Controller (gọi 2 nhịp -> dỗi tự ẩn -> đánh thức trách móc)
# ---------------------------------------------------------------------------


class IdlePoutState(str, Enum):
    ACTIVE = "ACTIVE"
    NUDGE_1 = "NUDGE_1"
    NUDGE_2 = "NUDGE_2"
    HIDING = "HIDING"
    HIDDEN = "HIDDEN"
    WAKING_SCOLD = "WAKING_SCOLD"


@dataclass(frozen=True)
class IdlePoutSettings:
    enabled: bool = True
    nudge_1_sec: float = 20.0
    nudge_2_sec: float = 40.0
    hide_sec: float = 60.0
    scold_hold_sec: float = 4.0
    use_llm_nudge2: bool = True
    keep_wake_word: bool = True
    hotkey: str = "Ctrl+Alt+B"

    @classmethod
    def from_config(cls) -> "IdlePoutSettings":
        n1 = max(5.0, float(getattr(config, "IDLE_POUT_NUDGE_1_SEC", 20.0)))
        n2 = max(n1 + 5.0, float(getattr(config, "IDLE_POUT_NUDGE_2_SEC", 40.0)))
        hd = max(n2 + 5.0, float(getattr(config, "IDLE_POUT_HIDE_SEC", 60.0)))
        hold = max(2.0, min(8.0, float(getattr(config, "IDLE_POUT_SCOLD_HOLD_SEC", 4.0))))
        return cls(
            enabled=bool(getattr(config, "IDLE_POUT_ENABLED", True)),
            nudge_1_sec=n1,
            nudge_2_sec=n2,
            hide_sec=hd,
            scold_hold_sec=hold,
            use_llm_nudge2=bool(getattr(config, "IDLE_POUT_USE_LLM_NUDGE2", True)),
            keep_wake_word=bool(getattr(config, "IDLE_POUT_KEEP_WAKE_WORD", True)),
            hotkey=str(getattr(config, "IDLE_POUT_HOTKEY", "Ctrl+Alt+B") or "").strip(),
        )


@dataclass
class PoutSnapshot:
    nudges_sent: int = 0
    last_nudge_text: str = ""
    hidden_at_mono: float = 0.0


_POUT_NUDGE_1_LINES: tuple[dict, ...] = (
    dict(
        reply="Này, bạn còn ở đó không thế?",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.64,
    ),
    dict(
        reply="Ê, đang bận gì mà im ắng thế?",
        emotion="to_mo",
        action="nhin_quanh",
        intensity=0.62,
    ),
    dict(
        reply="Ơi, ngồi nãy giờ mà chưa thấy bạn nói gì luôn nè.",
        emotion="vui",
        action="nhay_mat",
        intensity=0.60,
    ),
    dict(
        reply="Alo alo, bạn còn ngồi trước máy không đó?",
        emotion="to_mo",
        action="nghieng_dau",
        intensity=0.64,
    ),
    dict(
        reply="Này bạn ơi, sao tự dưng im re vậy?",
        emotion="to_mo",
        action="nghieng_to_mo",
        intensity=0.62,
    ),
    dict(
        reply="Có ai ở nhà không ta, mình ngồi đợi từ nãy giờ nè.",
        emotion="vui",
        action="nhun_nhay",
        intensity=0.60,
    ),
)

_POUT_NUDGE_2_LINES: tuple[dict, ...] = (
    dict(
        reply="Gọi thêm lần nữa nè, bạn định bơ mình thật đấy à?",
        emotion="tinh_nghich",
        action="lam_nung",
        intensity=0.70,
    ),
    dict(
        reply="Này, mình hỏi lần hai rồi đó nha, không trả lời là mình dỗi thật á!",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.72,
    ),
    dict(
        reply="Ủa, sao gọi mãi mà không thèm ngó mình một cái vậy?",
        emotion="lam_nung",
        action="lam_nung",
        intensity=0.68,
    ),
    dict(
        reply="Bạn đang tập trung lắm hả, hay cố tình làm ngơ mình đó?",
        emotion="tinh_nghich",
        action="nghieng_to_mo",
        intensity=0.68,
    ),
    dict(
        reply="Này ơi, thêm chút nữa mà vẫn im là mình trốn đi luôn đó nha.",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.70,
    ),
    dict(
        reply="Mình gọi tới lần hai rồi nè, quay lại nói với mình một câu đi!",
        emotion="lam_nung",
        action="lam_nung",
        intensity=0.68,
    ),
)

_POUT_HIDING_LINES: tuple[dict, ...] = (
    dict(
        reply="Gọi hai lần mà lơ mình luôn… thôi mình dỗi, trốn xuống góc nhỏ đây, lúc nào cần thì gọi nha.",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.76,
    ),
    dict(
        reply="Hừm, bị bơ đẹp rồi! Mình đi trốn tạm dưới khay đây, khi nào nhớ thì gọi Berry nha.",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.76,
    ),
    dict(
        reply="Thôi được rồi, không thèm nói chuyện với mình nữa chứ gì. Mình ẩn đi đây, cần thì gọi lại nhé!",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.74,
    ),
    dict(
        reply="Bơ mình lâu quá trời luôn… mình dỗi rồi, trốn xuống khay hệ thống nghỉ chút đây.",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.74,
    ),
    dict(
        reply="Gọi mãi chẳng ai thưa, tủi thân ghê. Mình tạm ẩn đây, lúc nào rảnh gọi Berry nhé.",
        emotion="gian_doi",
        action="cai_yeu",
        intensity=0.72,
    ),
)

_POUT_SCOLD_TEMPLATES_2: tuple[str, ...] = (
    "Hừm, nãy mình gọi tận {n} lần mà bạn bơ đẹp, giờ mới chịu gọi mình đó hả!",
    "Biết ngay thế nào cũng nhớ ra mình mà! Nãy gọi {n} lần không thèm trả lời luôn đó.",
    "Ủa giờ mới gọi Berry à? Lúc nãy mình gọi {n} lần mà bạn lơ đẹp luôn á!",
    "Hừm, dỗi nhẹ 3 giây nha! Nãy mình gọi tới {n} lần mà im re, giờ mới chịu gọi lại.",
)

_POUT_SCOLD_TEMPLATES_WITH_QUOTE: tuple[str, ...] = (
    "Hừm, nãy mình vừa hỏi \"{quote}\" mà bạn bơ luôn, giờ mới chịu gọi lại đó hả!",
    "Nãy mình gọi {n} lần, hỏi \"{quote}\" cũng chẳng thèm thưa, giờ mới nhớ tới Berry à!",
)

_POUT_SCOLD_TEMPLATES_GENERIC: tuple[str, ...] = (
    "Hừm, bỏ mình trốn dưới góc nhỏ nãy giờ, giờ mới chịu gọi lại đó hả!",
    "Giờ mới nhớ tới Berry à? Mình dỗi nhẹ một chút thôi đó nha.",
    "Lâu rồi mới thấy gọi lại nè, lần sau đừng bơ mình nữa nhé!",
)


def _compact_quote(text: str, max_len: int = 44) -> str:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return ""
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip(" ,.;:!?") + "…"


class IdlePoutController:
    """Máy trạng thái gọn cho cơ chế gọi 2 nhịp -> dỗi ẩn xuống khay -> trách móc khi gọi lại."""

    def __init__(
        self,
        settings: IdlePoutSettings | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._settings = settings or IdlePoutSettings.from_config()
        self._rng = rng or random.Random()
        self._state = IdlePoutState.ACTIVE
        self._snapshot = PoutSnapshot()
        self._recent_by_bucket: dict[str, list[str]] = {
            "nudge1": [],
            "nudge2": [],
            "hiding": [],
            "scold": [],
        }

    @property
    def state(self) -> IdlePoutState:
        return self._state

    @property
    def settings(self) -> IdlePoutSettings:
        return self._settings

    @property
    def snapshot(self) -> PoutSnapshot:
        return self._snapshot

    @property
    def is_hidden(self) -> bool:
        return self._state == IdlePoutState.HIDDEN

    @property
    def is_pouting_flow(self) -> bool:
        return self._state in (
            IdlePoutState.NUDGE_1,
            IdlePoutState.NUDGE_2,
            IdlePoutState.HIDING,
            IdlePoutState.HIDDEN,
        )

    def configure(self, **kwargs) -> IdlePoutSettings:
        cur = self._settings
        enabled = bool(kwargs.get("enabled", cur.enabled))
        n1 = max(5.0, float(kwargs.get("nudge_1_sec", cur.nudge_1_sec)))
        n2 = max(n1 + 5.0, float(kwargs.get("nudge_2_sec", cur.nudge_2_sec)))
        hd = max(n2 + 5.0, float(kwargs.get("hide_sec", cur.hide_sec)))
        hold = max(2.0, min(8.0, float(kwargs.get("scold_hold_sec", cur.scold_hold_sec))))
        use_llm = bool(kwargs.get("use_llm_nudge2", cur.use_llm_nudge2))
        keep_ww = bool(kwargs.get("keep_wake_word", cur.keep_wake_word))
        hotkey = str(kwargs.get("hotkey", cur.hotkey) or "").strip()
        self._settings = IdlePoutSettings(
            enabled=enabled,
            nudge_1_sec=n1,
            nudge_2_sec=n2,
            hide_sec=hd,
            scold_hold_sec=hold,
            use_llm_nudge2=use_llm,
            keep_wake_word=keep_ww,
            hotkey=hotkey,
        )
        if not enabled and self._state in (
            IdlePoutState.NUDGE_1,
            IdlePoutState.NUDGE_2,
            IdlePoutState.HIDING,
        ):
            self._state = IdlePoutState.ACTIVE
            self._snapshot = PoutSnapshot()
        return self._settings

    def _pick_from_bank(
        self, bucket: str, bank: tuple[dict, ...], topic: str, tone: str
    ) -> CompanionReply:
        recent = self._recent_by_bucket.setdefault(bucket, [])
        candidates = [item for item in bank if item["reply"] not in recent[-4:]]
        if not candidates:
            candidates = list(bank)
        chosen = self._rng.choice(candidates)
        recent.append(chosen["reply"])
        if len(recent) > 8:
            del recent[:-8]
        return CompanionReply(
            reply=config.adapt_legacy_vietnamese(chosen["reply"]),
            emotion=chosen["emotion"],
            action=chosen["action"],
            intensity=float(chosen["intensity"]),
            topic=topic,
        )

    def _pick_scold_text(self) -> str:
        recent = self._recent_by_bucket.setdefault("scold", [])
        n = int(self._snapshot.nudges_sent)
        quote = _compact_quote(self._snapshot.last_nudge_text)
        pool: list[str] = []
        if n >= 1 and quote:
            pool.extend(
                tpl.format(n=n, quote=quote) for tpl in _POUT_SCOLD_TEMPLATES_WITH_QUOTE
            )
        if n >= 2:
            pool.extend(tpl.format(n=n) for tpl in _POUT_SCOLD_TEMPLATES_2)
        if not pool:
            pool.extend(_POUT_SCOLD_TEMPLATES_GENERIC)
        candidates = [txt for txt in pool if txt not in recent[-3:]]
        if not candidates:
            candidates = pool
        chosen = self._rng.choice(candidates)
        recent.append(chosen)
        if len(recent) > 8:
            del recent[:-8]
        return config.adapt_legacy_vietnamese(chosen)

    def evaluate(
        self,
        idle_seconds: float,
        *,
        busy: bool = False,
        quiet: bool = False,
        fullscreen: bool = False,
        now_mono: float | None = None,
    ) -> tuple[IdlePoutState, CompanionReply | None]:
        """Đánh giá tiến trình dỗi ở nhịp 1s; chỉ trả CompanionReply khi đổi bước."""
        del now_mono
        if not self._settings.enabled or busy or quiet or fullscreen:
            return self._state, None
        if self._state in (
            IdlePoutState.HIDING,
            IdlePoutState.HIDDEN,
            IdlePoutState.WAKING_SCOLD,
        ):
            return self._state, None

        idle = max(0.0, float(idle_seconds))
        if self._state == IdlePoutState.ACTIVE and idle >= self._settings.nudge_1_sec:
            self._state = IdlePoutState.NUDGE_1
            line = self._pick_from_bank(
                "nudge1", _POUT_NUDGE_1_LINES, "idle_pout_nudge_1", "curious"
            )
            self._snapshot = PoutSnapshot(nudges_sent=1, last_nudge_text=line.reply)
            return self._state, line

        if self._state == IdlePoutState.NUDGE_1 and idle >= self._settings.nudge_2_sec:
            self._state = IdlePoutState.NUDGE_2
            line = self._pick_from_bank(
                "nudge2", _POUT_NUDGE_2_LINES, "idle_pout_nudge_2", "tease"
            )
            self._snapshot.nudges_sent = 2
            self._snapshot.last_nudge_text = line.reply
            return self._state, line

        if self._state == IdlePoutState.NUDGE_2 and idle >= self._settings.hide_sec:
            self._state = IdlePoutState.HIDING
            line = self._pick_from_bank(
                "hiding", _POUT_HIDING_LINES, "idle_pout_hiding", "pout"
            )
            return self._state, line

        return self._state, None

    def record_custom_nudge(self, text: str) -> None:
        clean = (text or "").strip()
        if clean:
            self._snapshot.last_nudge_text = clean

    def mark_hidden(self, now_mono: float | None = None) -> None:
        self._state = IdlePoutState.HIDDEN
        self._snapshot.hidden_at_mono = (
            time.monotonic() if now_mono is None else float(now_mono)
        )

    def wake(
        self,
        *,
        now_mono: float | None = None,
        source: str = "tray",
    ) -> CompanionReply | None:
        del now_mono, source
        if self._state != IdlePoutState.HIDDEN:
            self._state = IdlePoutState.ACTIVE
            self._snapshot = PoutSnapshot()
            return None
        self._state = IdlePoutState.WAKING_SCOLD
        text = self._pick_scold_text()
        return CompanionReply(
            reply=text,
            emotion="gian_doi",
            action="cai_yeu",
            intensity=0.76,
            topic="idle_pout_scold",
        )

    def finish_scold(self) -> None:
        if self._state == IdlePoutState.WAKING_SCOLD:
            self._state = IdlePoutState.ACTIVE
            self._snapshot = PoutSnapshot()

    def note_activity(self) -> bool:
        """Reset trạng thái khi người dùng tương tác. Trả True nếu vừa hủy tiến trình dỗi/ẩn."""
        cancelled = self._state in (
            IdlePoutState.NUDGE_1,
            IdlePoutState.NUDGE_2,
            IdlePoutState.HIDING,
            IdlePoutState.WAKING_SCOLD,
        )
        if self._state != IdlePoutState.HIDDEN:
            self._state = IdlePoutState.ACTIVE
            self._snapshot = PoutSnapshot()
        return cancelled


def is_foreground_fullscreen() -> bool:
    """True nếu cửa sổ đang focus trên Windows chạy chế độ toàn màn hình (game/video/slide)."""
    import os

    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        # 1. SHQueryUserNotificationState (QUNS_BUSY=2, D3D_FULL_SCREEN=3, PRESENTATION_MODE=4)
        state_val = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state_val))
        if hr == 0 and state_val.value in (2, 3, 4):
            return True

        # 2. Kiểm tra hình học cửa sổ foreground (bỏ qua desktop/shell)
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        cls_buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, cls_buf, 64)
        if cls_buf.value in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return False

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False

        class _MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        hmon = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return False
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return False
        mr = mi.rcMonitor
        return (
            rect.left <= mr.left
            and rect.top <= mr.top
            and rect.right >= mr.right
            and rect.bottom >= mr.bottom
            and (rect.right - rect.left) > 0
            and (rect.bottom - rect.top) > 0
        )
    except Exception:
        return False

