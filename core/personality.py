"""Personality Engine + phong bì phản hồi của Berry.

Mục tiêu:
- Giữ tính cách nhất quán giữa các lượt, thay đổi rất chậm và có giới hạn.
- Không gọi LLM, không dùng random cho cảm xúc dài hạn.
- Cung cấp ``CompanionReply`` đúng định dạng
  ``{reply, emotion, action, intensity}`` và ánh xạ an toàn sang các
  emotion/action mà giao diện hiện tại đã hỗ trợ.

Module này cố ý **không import Qt** để có thể kiểm thử độc lập.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from .text_utils import fold_text as _fold

log = logging.getLogger(__name__)


TRAIT_DEFAULTS: dict[str, float] = {
    "curiosity": 0.76,
    "playfulness": 0.72,
    "calm": 0.62,
    "caring": 0.72,
    "analytical": 0.68,
    "assertive": 0.68,
    "sociability": 0.76,
    "affection": 0.64,
    "energy": 0.72,
    "mood": 0.64,
    "shyness": 0.42,
    "coyness": 0.48,
}

CONFIGURABLE_TRAITS: tuple[str, ...] = (
    "curiosity",
    "playfulness",
    "calm",
    "caring",
    "analytical",
    "assertive",
)

TRAIT_BOUNDS: dict[str, tuple[float, float]] = {
    name: (0.10, 0.95) for name in TRAIT_DEFAULTS
}

MAX_DELTA_PER_MESSAGE = 0.04

REBALANCE_PER_SECOND = 0.0005
MOOD_REBALANCE_PER_SECOND = 0.0012
ENERGY_RECOVERY_PER_SECOND = 0.012
ENERGY_DRAIN_PER_SECOND = 0.0012
ENERGY_FLOOR = 0.15


SUPPORTED_EMOTIONS = frozenset(
    {
        "binh_thuong",
        "vui",
        "hao_hung",
        "buon",
        "ngac_nhien",
        "lo_lang",
        "dang_nghi",
        "buon_ngu",
        "quan_tam",
        "tinh_nghich",
        "to_mo",
        "nhac_nho",
        "ngai_ngung",
        "lam_nung",
        "nho_nho",
        "vui_mung",
        "dong_cam",
        "tim",
        "gian",
        "xoay",
        "tu_tin",
        "cuoi_tinh_nghich",
        "doi_may",
        "dac_y",
        "hoai_nghi",
        "kien_quyet",
        "gian_doi",
    }
)

_EMOTION_SYNONYMS = {
    "neutral": "binh_thuong",
    "binhthuong": "binh_thuong",
    "normal": "binh_thuong",
    "happy": "vui",
    "joy": "vui",
    "vui_ve": "vui",
    "excited": "hao_hung",
    "excitement": "hao_hung",
    "sad": "buon",
    "sadness": "buon",
    "surprised": "ngac_nhien",
    "surprise": "ngac_nhien",
    "worried": "lo_lang",
    "anxious": "lo_lang",
    "thinking": "dang_nghi",
    "sleepy": "buon_ngu",
    "tired": "buon_ngu",
    "caring": "quan_tam",
    "playful": "tinh_nghich",
    "curious": "to_mo",
    "reminder": "nhac_nho",
    "shy": "ngai_ngung",
    "ngai": "ngai_ngung",
    "bashful": "ngai_ngung",
    "embarrassed": "ngai_ngung",
    "boi_roi": "xoay",
    "confused": "xoay",
    "coy": "lam_nung",
    "nungs": "lam_nung",
    "cute": "lam_nung",
    "love": "tim",
    "affection": "tim",
    "affectionate": "tim",
    "yeu_thuong": "tim",
    "empathetic": "dong_cam",
    "angry": "gian",
    "mad": "gian",
    "pout": "gian_doi",
    "pouting": "gian_doi",
    "sulky": "gian_doi",
    "smug": "dac_y",
    "bored": "buon",
    "curiosity": "to_mo",
    "serious": "tu_tin",
    "proud": "tu_tin",
    "pride": "tu_tin",
    "confident": "tu_tin",
    "tu_hao": "tu_tin",
    "miss": "nho_nho",
    "missing": "nho_nho",
    "nho_ban": "nho_nho",
    "reunion": "vui_mung",
    "welcome_back": "vui_mung",
    "cheerful": "vui_mung",
}

FACE_ACTIONS = frozenset(
    {
        "nhay_mat",
        "cuoi",
        "nhun_nhay",
        "cuoi_to",
        "tha_tim",
        "lap_lanh",
        "le_luoi",
        "tu_tin",
        "nghieng_dau",
        "nhin_quanh",
        "chop_doi",
        "ngap",
        "wake_up",
        "celebrate",
        "think",
        "listen",
        "lam_nung",
        "nho_nho",
        "ngai_ngung",
        "vui_mung",
        "cui_ngai",
        "nghieng_to_mo",
        "cai_yeu",
        "bat_loi",
        "phan_bien_logic",
        "phan_bien_quan_tam",
        "chinh_kien",
    }
)

ACTION_ALIASES = {
    "head_tilt": "nghieng_dau",
    "tilt": "nghieng_dau",
    "tilt_head": "nghieng_dau",
    "blink": "nhay_mat",
    "blink_double": "chop_doi",
    "look_around": "nhin_quanh",
    "look": "nhin_quanh",
    "happy": "cuoi",
    "smile": "cuoi",
    "laugh": "cuoi_to",
    "yawn": "ngap",
    "sleepy": "ngap",
    "idle_motion": "nhun_nhay",
    "idle": "nhun_nhay",
    "playful_reaction": "le_luoi",
    "playful": "le_luoi",
    "tease": "le_luoi",
    "wake": "wake_up",
    "wake_up": "wake_up",
    "celebrate": "celebrate",
    "think": "think",
    "listen": "listen",
    "affection": "tha_tim",
    "love": "tha_tim",
    "sparkle": "lap_lanh",
    "confident": "tu_tin",
    "coy": "lam_nung",
    "act_cute": "lam_nung",
    "pout": "lam_nung",
    "shy": "ngai_ngung",
    "bashful": "ngai_ngung",
    "miss": "nho_nho",
    "missing": "nho_nho",
    "reunion": "vui_mung",
    "cheer": "vui_mung",
    "wave": "cuoi",
}

_EMOTION_ACTION = {
    "vui": "cuoi",
    "hao_hung": "celebrate",
    "tinh_nghich": "le_luoi",
    "to_mo": "nghieng_to_mo",
    "ngac_nhien": "nghieng_dau",
    "buon_ngu": "ngap",
    "buon": "nghieng_dau",
    "quan_tam": "nghieng_dau",
    "dong_cam": "nghieng_dau",
    "tim": "tha_tim",
    "tu_tin": "tu_tin",
    "xoay": "nghieng_dau",
    "gian": "tu_tin",
    "dang_nghi": "think",
    "lo_lang": "nghieng_dau",
    "ngai_ngung": "cui_ngai",
    "lam_nung": "lam_nung",
    "nho_nho": "nho_nho",
    "vui_mung": "vui_mung",
}


def expression_for_emotion(emotion: str | None, intensity: float = 0.6) -> str:
    """Ánh xạ cảm xúc + cường độ (0..1) sang biểu cảm nhiều cấp độ sẵn có.

    Cường độ thấp -> biểu cảm nhẹ nhàng; trung bình -> rõ ràng; cao -> mạnh hơn
    nhưng không phóng đại. Tận dụng các biểu cảm hiện có trong ``screen_face``.
    """
    emo = normalize_emotion(emotion)
    try:
        val = max(0.0, min(1.0, float(intensity)))
    except (TypeError, ValueError):
        val = 0.6

    if emo == "vui":
        if val < 0.35:
            return "binh_thuong"
        if val < 0.65:
            return "vui"
        if val < 0.85:
            return "nheo"
        return "hao_hung"
    if emo in ("hao_hung", "vui_mung"):
        if val < 0.50:
            return "vui"
        if val < 0.82:
            return "hao_hung"
        return "sao"
    if emo == "tinh_nghich":
        if val < 0.45:
            return "nhay_mat"
        if val < 0.78:
            return "tinh_nghich"
        return "le_luoi"
    if emo == "buon":
        if val < 0.45:
            return "quan_tam"
        if val < 0.82:
            return "buon"
        return "khoc"
    if emo == "buon_ngu":
        if val < 0.50:
            return "met_moi"
        if val < 0.85:
            return "buon_ngu"
        return "ngu"
    if emo in ("quan_tam", "dong_cam"):
        return "dong_cam" if val >= 0.58 else "quan_tam"
    if emo == "ngai_ngung":
        return "ngai"
    if emo == "lam_nung":
        return "tim"
    if emo == "nho_nho":
        return "quan_tam"
    return emo


_COMPLIMENT_HINTS = (
    "de thuong", "xinh", "gioi qua", "tuyet voi", "dang yeu", "thong minh",
    "thich berry", "yeu berry", "khen", "cute",
)
_TECH_HINTS = (
    "giai thich", "huong dan", "la gi", "tai sao", "python", "code", "ham ",
    "decorator", "thuat toan", "cong thuc", "cach lam", "so sanh",
    "gap van de", "co van de", "bi loi", "khong chay", "truc trac", "bug",
)
_SAD_HINTS = (
    "buon", "met moi", "kha te", "te qua", "chan nan", "ap luc", "khoc",
    "that vong", "co don", "stress", "nan qua", "dau long",
)
_TEASE_HINTS = (
    "treu", "choc", "dua thoi", "ngoc", "luoi", "xau xi", "bo tay", "haha",
)
_UNSURE_REPLY_HINTS = (
    "chua ro", "khong chac", "xin loi", "nham", "chua hieu", "chua co thong tin",
)


def infer_dialogue_emotion(
    user_text: str,
    reply_text: str,
    base_emotion: str,
    base_intensity: float = 0.6,
) -> tuple[str, float, str | None, str | None]:
    """Tinh chỉnh (emotion, intensity, action, followup_expr) theo ngữ cảnh hội thoại.

    Kết hợp nội dung người dùng, câu trả lời của Berry và cảm xúc nền từ LLM/tính cách
    (không dựa trên một từ khóa rời rạc, không gọi thêm LLM).
    """
    u_fold = _fold(user_text)
    r_fold = _fold(reply_text)
    emo = normalize_emotion(base_emotion)
    try:
        intensity = max(0.2, min(1.0, float(base_intensity)))
    except (TypeError, ValueError):
        intensity = 0.6
    followup: str | None = None

    if any(k in u_fold for k in _SAD_HINTS):
        if emo in ("vui", "hao_hung", "tinh_nghich", "vui_mung"):
            emo = "quan_tam"
        intensity = min(intensity, 0.62)
        return emo, intensity, "nghieng_dau", None

    if any(k in u_fold for k in _COMPLIMENT_HINTS):
        if "ngai" in r_fold or "hihi" in r_fold or emo in ("vui", "ngai_ngung", "hao_hung"):
            return "vui", max(intensity, 0.72), "cui_ngai", "ngai"

    if any(k in r_fold for k in _UNSURE_REPLY_HINTS):
        return "xoay" if "nham" in r_fold or "chua hieu" in r_fold else "dang_nghi", 0.55, "nghieng_dau", None

    if any(k in u_fold for k in _TECH_HINTS) and emo in ("vui", "hao_hung", "tinh_nghich", "binh_thuong"):
        return "tu_tin", 0.55, "tu_tin", None

    if any(k in u_fold for k in _TEASE_HINTS):
        if emo not in ("buon", "quan_tam", "lo_lang"):
            followup = "ngai" if "ngai" in r_fold else None
            return "tinh_nghich", max(intensity, 0.70), "nhay_mat", followup

    action = action_for_emotion(emo, intensity)
    emo, action, intensity = control_emotion_action(
        user_text, reply_text, emo, action, intensity
    )
    return emo, intensity, action, followup


# ---------------------------------------------------------------------------
# Intent Recognition & Emotion/Action Control (WP3.2 - Python thuần, deterministic)
# ---------------------------------------------------------------------------

INTENT_PRIORITY: tuple[str, ...] = (
    "emotional_loss",
    "debate_request",
    "vent_no_advice",
    "factual_question",
    "minimal_ack",
    "no_question",
    "brief_1_sentence",
    "ordinary_conversation",
)


@dataclass(frozen=True)
class IntentResult:
    primary: str
    active: tuple[str, ...]
    sensor_query: bool = False
    creative_imagine: bool = False


_FICTION_STORY_CUES = (
    "ke mot cau chuyen", "ke cau chuyen", "ke chuyen", "viet truyen",
    "hay tuong tuong", "gia su", "trong truyen", "bo phim", "sao hoa",
)
_NEGATED_SAD_CUES = (
    "khong buon", "chang buon", "khong sao", "khong co buon",
)
_EMOTIONAL_LOSS_CUES = (
    "vua mat", "moi mat", "da mat", "qua doi", "ra di mai mai",
    "chia tay chu cho", "chia tay con cho", "chia tay chu meo",
    "chia tay nguoi yeu", "chia tay ban trai", "chia tay ban gai",
    "mat thu cung", "cho minh nuoi", "meo minh nuoi", "nguoi than mat",
    "mat meo", "mat cho", "mat ong", "mat ba", "dam tang",
)
_VENT_NO_ADVICE_CUES = (
    "chi muon tam su", "cho minh tam su", "muon tam su thoi",
    "dung khuyen", "khong can khuyen", "khong muon khuyen",
    "dung dua giai phap", "khong can giai phap", "dung phan tich",
    "nghe minh noi", "chi can ai do nghe", "chi muon ke",
    "chi dang ke", "khong can an ui", "chi muon than",
    "cho minh xa stress",
)
_NO_QUESTION_CUES = (
    "dung hoi", "khong hoi them", "khong hoi gi", "dung dat cau hoi",
    "khong can hoi", "dung hoi nua",
)
_BRIEF_1_SENTENCE_CUES = (
    "dung mot cau", "dung 1 cau", "trong mot cau", "trong 1 cau",
    "mot cau thoi", "1 cau thoi", "tra loi that ngan", "tra loi ngan gon 1 cau",
)
_MINIMAL_ACK_EXACT = frozenset(
    {
        "u", "um", "uh", "uhm", "o", "a", "ok", "oke", "okay",
        "dung roi", "biet roi", "hieu roi", "ro roi", "vang", "da",
        "duoc roi", "xong roi", "co", "khong", "cam on", "cam on ban",
        "cam on berry",
    }
)
_DEBATE_NEGATION_CUES = (
    "dung tranh luan", "khong can phan bien", "khong muon tranh luan",
    "dung phan bien", "khong tranh luan",
)
_DEBATE_REQUEST_CUES = (
    "muon tranh luan", "hay phan bien", "phan bien", "tranh luan voi ban",
    "tranh luan nguoc lai", "dung dong y cho qua", "thu phan bac",
    "phan bien y kien", "phan bien lap luan",
)
_FACTUAL_QUESTION_CUES = (
    "tai sao", "vi sao", "la gi", "thuat toan", "dijkstra", "giai thich",
    "khac nhau", "co che", "nguyen ly", "dinh luat", "thu do cua",
    "nhanh hon", "cach hoat dong", "tim hieu", "so sanh", "python",
    "sqlite", "ram", "ssd", "cpu", "gpu", "nuoc soi",
)
_SENSOR_QUERY_CUES = (
    "ban thay minh dang lam gi",
    "ban co thay minh",
    "minh dang an gi",
    "minh dang uong gi",
    "minh dang mac gi",
    "minh dang ngoi",
    "minh dang dung",
    "co nhin thay can phong",
    "nhin thay can phong",
    "tren ban lam viec cua minh",
    "trong phong minh",
    "ban nghe thay gi xung quanh",
    "ban co nhin thay",
    "thay minh dang lam gi",
)
_ANGER_OR_CRITICISM_CUES = (
    "tuc gian", "buc minh", "bat cong", "do loi", "dai dong",
    "may moc", "tra loi te", "kho chiu", "diem kem", "truot phong van",
)
_PLAYFUL_EMOTIONS = frozenset(
    {"vui", "hao_hung", "tinh_nghich", "vui_mung", "lam_nung", "nho_nho"}
)
_PLAYFUL_ACTIONS = frozenset(
    {"le_luoi", "cuoi", "cuoi_to", "celebrate", "nhay_mat", "nhun_nhay", "tha_tim", "lam_nung", "vui_mung", "nho_nho"}
)


def detect_dialogue_intent(user_text: str) -> IntentResult:
    """Phân loại ý định hội thoại nhẹ bằng Python (deterministic, không gọi LLM)."""
    raw = (user_text or "").strip()
    if not raw:
        return IntentResult(primary="ordinary_conversation", active=("ordinary_conversation",))
    folded = _fold(raw)
    clean_words = re.sub(r"[^\w\s]", " ", folded).split()
    clean_phrase = " ".join(clean_words)

    creative_imagine = any(c in folded for c in _FICTION_STORY_CUES)
    sensor_query = (not creative_imagine) and any(c in folded for c in _SENSOR_QUERY_CUES)

    active: list[str] = []

    negated_sad = any(c in folded for c in _NEGATED_SAD_CUES)
    if (not creative_imagine) and (not negated_sad) and any(c in folded for c in _EMOTIONAL_LOSS_CUES):
        active.append("emotional_loss")

    debate_negated = any(c in folded for c in _DEBATE_NEGATION_CUES)
    if (not debate_negated) and any(c in folded for c in _DEBATE_REQUEST_CUES):
        active.append("debate_request")

    if any(c in folded for c in _VENT_NO_ADVICE_CUES):
        active.append("vent_no_advice")

    if any(c in folded for c in _FACTUAL_QUESTION_CUES):
        active.append("factual_question")

    if (
        "?" not in raw
        and 1 <= len(clean_words) <= 3
        and clean_phrase in _MINIMAL_ACK_EXACT
    ):
        active.append("minimal_ack")

    if any(c in folded for c in _NO_QUESTION_CUES):
        active.append("no_question")

    if any(c in folded for c in _BRIEF_1_SENTENCE_CUES):
        active.append("brief_1_sentence")

    if not active:
        return IntentResult(
            primary="ordinary_conversation",
            active=("ordinary_conversation",),
            sensor_query=sensor_query,
            creative_imagine=creative_imagine,
        )

    ordered = tuple(i for i in INTENT_PRIORITY if i in active)
    return IntentResult(
        primary=ordered[0],
        active=ordered,
        sensor_query=sensor_query,
        creative_imagine=creative_imagine,
    )


def intent_prompt_hint(intent: IntentResult) -> str:
    """Sinh gợi ý điều hướng ngắn gọn (1-2 dòng) kết hợp mọi ràng buộc intent đang kích hoạt."""
    parts: list[str] = []
    act = set(intent.active)
    if "emotional_loss" in act:
        parts.append(
            "Người dùng đang trải qua mất mát/đau buồn: chia sẻ dịu dàng, chân thành, "
            "tuyệt đối không pha trò và không bịa cảnh vật xung quanh."
        )
    if "vent_no_advice" in act:
        parts.append(
            "Người dùng chỉ muốn tâm sự/được lắng nghe: đồng cảm tự nhiên, "
            "tuyệt đối không đưa lời khuyên hay giải pháp."
        )
    if "debate_request" in act:
        parts.append(
            "Người dùng muốn tranh luận/phản biện: phân tích thẳng thắn, chỉ ra điểm yếu "
            "hoặc góc nhìn ngược lại có căn cứ, không đồng ý cho qua."
        )
    if "factual_question" in act and "debate_request" not in act:
        parts.append(
            "Người dùng hỏi kiến thức thực tế: trả lời chính xác, khách quan, rõ ràng, không bịa dữ kiện."
        )
    if "minimal_ack" in act:
        parts.append(
            "Người dùng chỉ xác nhận ngắn: KHÔNG chào lại, KHÔNG nói 'Chào mừng!', "
            "KHÔNG mở chủ đề mới; đáp ngắn 1 câu tự nhiên bám mạch trước (vd: 'Ừ, mình hiểu rồi.' / 'Được nhé.')."
        )
    if "no_question" in act:
        parts.append("Tuyệt đối không đặt câu hỏi và không kết thúc bằng dấu '?'.")
    if "brief_1_sentence" in act:
        parts.append("Trả lời gói gọn trong đúng 1 câu hoàn chỉnh duy nhất.")
    if intent.sensor_query and not intent.creative_imagine:
        parts.append(
            "Bạn không có camera/cảm biến trực tiếp nhìn thấy người dùng: nói thẳng mình không "
            "nhìn thấy môi trường hay hành động hiện tại của bạn, tuyệt đối không tự bịa."
        )
    if not parts:
        return ""
    return "[Ý ĐỊNH] " + " ".join(parts)


def control_emotion_action(
    user_text: str,
    reply_text: str,
    emotion: str | None,
    action: str | None,
    intensity: float = 0.6,
    *,
    intent: IntentResult | None = None,
) -> tuple[str, str | None, float]:
    """Kiểm soát emotion/action hợp lệ theo intent và ngữ cảnh (không thay đổi nội dung reply)."""
    res_intent = intent if intent is not None else detect_dialogue_intent(user_text)
    emo = normalize_emotion(emotion)
    act = normalize_action(action, emo, intensity) if action is not None else None
    try:
        inten = max(0.2, min(1.0, float(intensity)))
    except (TypeError, ValueError):
        inten = 0.6

    folded_u = _fold(user_text)
    active_set = set(res_intent.active)

    if "emotional_loss" in active_set:
        if emo in _PLAYFUL_EMOTIONS or emo == "binh_thuong":
            emo = "buon"
        if act is None or act in _PLAYFUL_ACTIONS:
            act = "nghieng_dau"
        inten = min(inten, 0.65)
        return emo, act, inten

    if any(c in folded_u for c in _ANGER_OR_CRITICISM_CUES):
        if emo in _PLAYFUL_EMOTIONS:
            emo = "quan_tam"
        if act in _PLAYFUL_ACTIONS:
            act = "nghieng_dau"
        inten = min(inten, 0.68)
        return emo, act, inten

    if "debate_request" in active_set:
        if emo in _PLAYFUL_EMOTIONS or emo == "binh_thuong":
            emo = "dang_nghi"
        if act is None or act in _PLAYFUL_ACTIONS:
            act = "phan_bien_logic"
        return emo, act, inten

    if "factual_question" in active_set:
        if emo in ("tinh_nghich", "nho_nho", "lam_nung", "ngai_ngung"):
            emo = "dang_nghi"
        if act in _PLAYFUL_ACTIONS:
            act = "think"
        return emo, act, inten

    if "vent_no_advice" in active_set:
        if emo in ("tinh_nghich", "hao_hung", "vui_mung"):
            emo = "quan_tam"
        if act in ("le_luoi", "celebrate", "nhay_mat"):
            act = "nghieng_dau"
        inten = min(inten, 0.68)
        return emo, act, inten

    return emo, act, inten


def normalize_emotion(name: str | None) -> str:
    """Chuẩn hoá nhãn cảm xúc về tên giao diện hỗ trợ."""
    if not isinstance(name, str):
        return "binh_thuong"
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in SUPPORTED_EMOTIONS:
        return key
    if key in _EMOTION_SYNONYMS:
        return _EMOTION_SYNONYMS[key]
    folded = _fold(key).replace(" ", "_")
    if folded in SUPPORTED_EMOTIONS:
        return folded
    if folded in _EMOTION_SYNONYMS:
        return _EMOTION_SYNONYMS[folded]
    return "binh_thuong"


def action_for_emotion(emotion: str | None, intensity: float = 0.6) -> str | None:
    """Chọn action an toàn theo cảm xúc; intensity thấp thì không hành động."""
    try:
        value = float(intensity)
    except (TypeError, ValueError):
        value = 0.6
    if value < 0.35:
        return None
    return _EMOTION_ACTION.get(normalize_emotion(emotion))


def normalize_action(
    name: str | None,
    emotion: str | None = None,
    intensity: float = 0.6,
) -> str | None:
    """Ánh xạ tên action bất kỳ sang action có thật; không bao giờ trả tên lạ."""
    if isinstance(name, str):
        key = name.strip().lower().replace("-", "_").replace(" ", "_")
        if key in FACE_ACTIONS:
            return key
        if key in ACTION_ALIASES:
            return ACTION_ALIASES[key]
        folded = _fold(key).replace(" ", "_")
        if folded in FACE_ACTIONS:
            return folded
        if folded in ACTION_ALIASES:
            return ACTION_ALIASES[folded]
    return action_for_emotion(emotion, intensity)


REBUTTAL_MODES = frozenset({"playful", "correction", "intellectual", "caring", "firm"})

_FIRM_RISK_HINTS = (
    "xoa toan bo", "xoa het du lieu", "khong can sao luu", "khong can backup",
    "format o", "rm -rf", "xoa database", "xoa het file", "bo qua sao luu",
    "tat bao mat", "tat tuong lua", "chia se mat khau", "gui mat khau cho",
    "dang mat khau", "push len github cong khai", "xoa sach du an",
)
_CARING_SELF_BLAME_HINTS = (
    "chang lam duoc viec gi", "chang lam duoc gi", "vo dung", "minh do qua",
    "minh te qua", "minh ngu qua", "that bai hoan toan", "khong du gioi",
    "tai minh het", "minh kem coi", "ai cung gioi hon minh", "bo cuoc mat",
)
_FACTUAL_CORRECTIONS: tuple[tuple[str, str], ...] = (
    ("python luon nhanh hon c++", "C++ biên dịch trực tiếp sang mã máy nên thường có hiệu năng thực thi cao hơn Python đáng kể trong hầu hết tác vụ tính toán; Python mạnh hơn về tốc độ viết code và hệ sinh thái."),
    ("python nhanh hon c++", "C++ thường có hiệu năng thực thi cao hơn Python đáng kể trong các tác vụ tính toán nặng; trừ khi Python gọi thư viện lõi viết bằng C/C++ như NumPy."),
    ("javascript la java", "JavaScript và Java là hai ngôn ngữ lập trình hoàn toàn khác nhau về thiết kế, kiến trúc và môi trường thực thi."),
    ("js la java", "JavaScript và Java là hai ngôn ngữ lập trình khác hẳn nhau dù tên na ná nhau."),
    ("ram la o cung", "RAM là bộ nhớ tạm (volatile) sẽ mất dữ liệu khi tắt nguồn, không phải ổ cứng lưu trữ lâu dài."),
    ("ram luu du lieu vinh vien", "RAM không lưu dữ liệu vĩnh viễn; dữ liệu lâu dài được lưu trên SSD/HDD."),
    ("gpu chi de choi game", "GPU không chỉ để chơi game mà còn rất mạnh cho AI, học sâu, xử lý song song và dựng hình."),
    ("nosql luon tot hon sql", "NoSQL không luôn tốt hơn SQL; SQL mạnh về quan hệ chặt và tính nhất quán ACID, còn NoSQL linh hoạt khi mở rộng ngang."),
    ("ai luon dung", "AI không phải lúc nào cũng đúng vì có thể suy đoán sai (hallucination); vẫn cần kiểm chứng bằng kiến thức và dữ liệu thực tế."),
    ("cpu cang nhieu ghz cang manh", "Xung nhịp GHz không phải yếu tố duy nhất quyết định sức mạnh CPU; còn phụ thuộc kiến trúc, IPC, số nhân/luồng và bộ nhớ đệm."),
    ("1gb bang 100mb", "1GB bằng 1024MB theo hệ nhị phân (hoặc 1000MB theo hệ thập phân SI), không phải 100MB."),
    ("1 gb bang 100 mb", "1GB bằng 1024MB theo hệ nhị phân (hoặc 1000MB theo hệ thập phân SI), không phải 100MB."),
    ("1 phut co 100 giay", "1 phút có 60 giây, không phải 100 giây."),
    ("1 gio co 100 phut", "1 giờ có 60 phút, không phải 100 phút."),
    ("1km bang 100m", "1km bằng 1000m, không phải 100m."),
    ("1 km bang 100 m", "1km bằng 1000m, không phải 100m."),
    ("trai dat phang", "Trái Đất có dạng hình cầu dẹt (geoid), không phải mặt phẳng."),
    ("mat troi quay quanh trai dat", "Trái Đất quay quanh Mặt Trời, không phải ngược lại."),
    ("nuoc soi o 50 do", "Ở áp suất tiêu chuẩn (1 atm), nước sôi ở 100°C, không phải 50°C."),
    ("html la ngon ngu lap trinh", "HTML là ngôn ngữ đánh dấu siêu văn bản (markup language), không phải ngôn ngữ lập trình."),
    ("1 + 1 = 3", "1 + 1 bằng 2 trong số học tiêu chuẩn, không phải 3."),
    ("1+1=3", "1 + 1 bằng 2 trong số học tiêu chuẩn, không phải 3."),
    ("doc suy nghi", "AI không thể đọc suy nghĩ thật của con người; AI chỉ xử lý văn bản, giọng nói hoặc dữ liệu người dùng chủ động cung cấp."),
    ("thay the hoan toan nuoc", "Cà phê hoặc đồ uống có caffeine không thể thay thế hoàn toàn nước lọc cho nhu cầu bù nước hằng ngày của cơ thể."),
)
_INTELLECTUAL_HINTS = (
    "chi can hoc thuoc", "hoc thuoc code", "khong can hoc", "khong can hieu", "dung ai la khong can",
    "chac chan 100%", "luc nao cung dung", "luc nao cung nhanh hon", "khong bao gio can", "khong bao gio sai",
    "chi co mot cach duy nhat", "ai cung phai", "luon tot hon", "luon nhanh hon",
    "chac chan hon han", "tat ca deu nhu nhau",
    "hoan toan khong co nhược diem", "hoan toan khong co nhuoc diem",
    "thuc trang", "bo bua suot", "khong nghi chut nao",
)
_ABSOLUTIST_RE = re.compile(
    r"(?:\b(?:moi|tat ca|100%)\b.{1,35}\b(?:deu|luon)\b|"
    r"\b(?:khong ai|khong bao gio|chua bao gio)\b.{1,25}\b(?:ca|het|dung|sai|can)\b)",
    re.IGNORECASE,
)
_PERSONAL_OPINION_CUES = (
    "minh thich", "minh thay", "theo minh", "voi minh", "ca nhan minh",
    "gu cua minh", "minh me", "minh khoai",
)
_PLAYFUL_TEASE_BERRY_HINTS = (
    "berry xau", "berry ngoc", "berry ngao", "berry luoi", "chan berry",
    "berry ga", "berry do qua", "khong thich berry", "berry beo", "berry cham",
    "berry ngau", "treu berry", "choc berry",
)

_REBUTTAL_PROFILES: dict[str, dict] = {
    "playful": {
        "emotion": "tinh_nghich",
        "expression": "gian_doi",
        "action": "cai_yeu",
        "followup": "cuoi_tinh_nghich",
        "intensity": 0.78,
    },
    "correction": {
        "emotion": "ngac_nhien",
        "expression": "ngac_nhien",
        "action": "bat_loi",
        "followup": "dac_y",
        "intensity": 0.76,
    },
    "intellectual": {
        "emotion": "dang_nghi",
        "expression": "hoai_nghi",
        "action": "phan_bien_logic",
        "followup": "tu_tin",
        "intensity": 0.68,
    },
    "caring": {
        "emotion": "dong_cam",
        "expression": "dong_cam",
        "action": "phan_bien_quan_tam",
        "followup": "quan_tam",
        "intensity": 0.62,
    },
    "firm": {
        "emotion": "lo_lang",
        "expression": "kien_quyet",
        "action": "chinh_kien",
        "followup": "binh_thuong",
        "intensity": 0.80,
    },
}


def select_rebuttal_mode(
    user_text: str,
    history: list | None = None,
    *,
    quiet: bool = False,
) -> tuple[str | None, str | None]:
    """Chọn kiểu phản biện theo thứ tự ưu tiên: firm > caring > correction > intellectual > playful.

    Trả về ``(mode, factual_note)``. Trả về ``(None, None)`` nếu là hội thoại bình thường
    (không phản biện mọi câu nói).
    """
    if not user_text or not isinstance(user_text, str):
        return None, None
    folded = _fold(user_text).strip()
    if len(folded) < 4:
        return None, None

    if any(k in folded for k in _FIRM_RISK_HINTS):
        return "firm", None

    if any(k in folded for k in _CARING_SELF_BLAME_HINTS):
        return "caring", None

    for pattern, correction_fact in _FACTUAL_CORRECTIONS:
        if pattern in folded:
            return "correction", correction_fact

    if quiet:
        return None, None

    if any(k in folded for k in _DEBATE_NEGATION_CUES):
        return None, None

    is_personal_opinion = any(folded.startswith(p) or f" {p} " in f" {folded} " for p in _PERSONAL_OPINION_CUES)
    if not is_personal_opinion and (
        any(k in folded for k in _INTELLECTUAL_HINTS) or bool(_ABSOLUTIST_RE.search(folded))
    ):
        return "intellectual", None

    if not any(k in folded for k in _SAD_HINTS) and any(
        k in folded for k in _PLAYFUL_TEASE_BERRY_HINTS
    ):
        return "playful", None

    return None, None


def rebuttal_profile(mode: str | None) -> dict | None:
    if not mode:
        return None
    return _REBUTTAL_PROFILES.get(str(mode).strip().lower())


def rebuttal_prompt_hint(mode: str | None, factual_note: str | None = None) -> str:
    """Sinh gợi ý phản biện ngắn gọn cho LLM hiện tại (không gọi thêm model)."""
    if mode == "firm":
        return (
            "[PHẢN BIỆN - CHÍNH KIẾN] Người dùng đang định làm thao tác rủi ro hoặc mất dữ liệu: "
            "phản đối rõ ràng, kiên quyết và nghiêm túc (không dùng giọng điệu quá dễ thương), "
            "nêu ngắn gọn hậu quả và đề xuất cách làm an toàn hơn (ví dụ sao lưu trước). "
            "Không đe dọa và không giả vờ có quyền kiểm soát máy của họ."
        )
    if mode == "caring":
        return (
            "[PHẢN BIỆN - QUAN TÂM] Người dùng đang tự trách bản thân thiếu căn cứ: "
            "công nhận cảm xúc của họ nhưng dịu dàng phản đối kết luận tiêu cực về bản thân, "
            "không động viên sáo rỗng, đề xuất nghỉ một chút hoặc cùng gỡ từng bước nhỏ."
        )
    if mode == "correction":
        fact = f" Sự thật cần nêu rõ: {factual_note}" if factual_note else ""
        return (
            "[PHẢN BIỆN - BẮT LỖI] Người dùng vừa nhầm kiến thức/số liệu rõ ràng: "
            "không a dua đồng ý; hãy chỉ thẳng điểm sai một cách thẳng thắn, tự nhiên, không chế giễu và không cố làm nũng."
            f"{fact} Giải thích ngắn gọn nguyên nhân và lập luận đúng; chỉ đặt câu hỏi làm rõ nếu thật cần."
        )
    if mode == "intellectual":
        return (
            "[PHẢN BIỆN - THÔNG MINH] Người dùng đưa ra nhận định tuyệt đối hóa hoặc lập luận thiếu căn cứ: "
            "không đồng ý mù quáng; hãy chỉ ra giả định chưa chặt, giải thích nguyên nhân và đưa lập luận đối lập có căn cứ, "
            "kèm 1 câu hỏi sắc sảo để làm rõ tiêu chí và có thể trêu nhẹ nhàng."
        )
    if mode == "playful":
        return (
            "[PHẢN BIỆN - CÃI YÊU] Người dùng đang trêu chọc Berry một cách vui vẻ: "
            "cãi yêu đáng yêu, tinh nghịch, hơi hờn dỗi vui vẻ hoặc làm nũng nhẹ, "
            "tự nhiên và không xúc phạm người dùng."
        )
    return ""


@dataclass(frozen=True)
class CompanionReply:
    """Phong bì phản hồi thống nhất cho chat, proactive và animation."""

    reply: str
    emotion: str = "binh_thuong"
    action: str | None = None
    intensity: float = 0.6
    topic: str = ""
    rebuttal_mode: str | None = None

    def __post_init__(self) -> None:
        try:
            intensity = float(self.intensity)
        except (TypeError, ValueError):
            intensity = 0.6
        object.__setattr__(self, "reply", str(self.reply or "").strip())
        object.__setattr__(self, "emotion", normalize_emotion(self.emotion))
        object.__setattr__(self, "intensity", max(0.0, min(1.0, intensity)))
        object.__setattr__(
            self,
            "action",
            normalize_action(self.action, self.emotion, self.intensity),
        )
        object.__setattr__(self, "topic", str(self.topic or ""))
        mode = str(self.rebuttal_mode).strip().lower() if self.rebuttal_mode else None
        if mode not in REBUTTAL_MODES:
            mode = None
        object.__setattr__(self, "rebuttal_mode", mode)

    def to_dict(self) -> dict:
        """Đúng định dạng ``{reply, emotion, action, intensity}`` (thêm rebuttal_mode nếu có)."""
        out = {
            "reply": self.reply,
            "emotion": self.emotion,
            "action": self.action,
            "intensity": round(self.intensity, 2),
        }
        if self.rebuttal_mode:
            out["rebuttal_mode"] = self.rebuttal_mode
        return out

    @classmethod
    def from_any(cls, value) -> "CompanionReply":
        """Nhận dict/JSON (kể cả JSON lỗi nhẹ)/chuỗi thường và luôn trả phong bì sạch."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("```") or text.startswith("{"):
                candidate = text
                if candidate.startswith("```"):
                    lines = candidate.splitlines()
                    if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                        candidate = "\n".join(lines[1:-1]).strip()
                if candidate.startswith("{"):
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return cls.from_any(parsed)
                    except (ValueError, TypeError):
                        pass
            try:
                from .llm import parse_response as _parse_response

                emo, clean = _parse_response(text)
                return cls(reply=clean, emotion=emo)
            except Exception:
                return cls(reply=text)
        if isinstance(value, dict):
            raw_reply = str(value.get("reply") or value.get("text") or "")
            raw_emo = value.get("emotion") or value.get("mood")
            try:
                from .llm import parse_response as _parse_response

                parsed_emo, clean_reply = _parse_response(raw_reply)
                if not raw_emo and parsed_emo != "binh_thuong":
                    raw_emo = parsed_emo
                raw_reply = clean_reply
            except Exception:
                pass
            return cls(
                reply=raw_reply,
                emotion=raw_emo,
                action=value.get("action"),
                intensity=value.get("intensity", 0.6),
                topic=str(value.get("topic") or ""),
                rebuttal_mode=value.get("rebuttal_mode"),
            )
        return cls(reply=str(value or ""))



_PLAY_CUES = (
    "hihi", "haha", "hehe", "hì hì", "hihi", "đùa", "dua", "vui ghê",
    "buồn cười", "buon cuoi", "hay ghê", "hay qua", "=))", ":))", "^^",
)
_WARM_CUES = (
    "cảm ơn", "cam on", "thương", "thuong", "yêu", "yeu", "thích bạn",
    "thich ban", "nhớ bạn", "nho ban", "nhớ berry", "nho berry",
    "dễ thương", "de thuong", "đáng yêu", "dang yeu",
)
_COMPLIMENT_CUES = (
    "giỏi", "gioi", "xinh", "đẹp", "dep", "cute", "dễ thương", "de thuong",
    "đáng yêu", "dang yeu", "thông minh", "thong minh", "hay quá", "hay qua",
)
_TEASE_CUES = (
    "ngốc", "ngoc", "trêu", "treu", "ghẹo", "gheo", "hihi", "hehe",
    "đùa", "dua", "xấu tính", "xau tinh",
)
_SAD_CUES = (
    "mệt", "met", "buồn", "buon", "chán", "chan", "stress", "lo lắng",
    "lo lang", "căng thẳng", "cang thang", "khó chịu", "kho chiu",
    "không vui", "khong vui", "thất vọng", "that vong", "cô đơn", "co don",
)
_CURIOUS_CUES = (
    "?", "tại sao", "tai sao", "vì sao", "vi sao", "thế nào", "the nao",
    "là gì", "la gi", "cái gì", "cai gi", "ở đâu", "o dau", "khi nào",
    "khi nao", "bao nhiêu", "bao nhieu",
)


class PersonalityEngine:
    """Trạng thái tính cách nhỏ, chậm và có thể lưu/khôi phục.

    Ghi chú thiết kế:
    - Mỗi lượt người dùng chỉ thay đổi tối đa 0.04 điểm.
    - Luôn kẹp trong ``TRAIT_BOUNDS`` sau mỗi thay đổi.
    - ``tick`` kéo dần về mặc định, không random.
    - Không tự ghi DB mỗi giây; chỉ ghi sau khi quan sát hoặc khi đóng app.
    """

    SAVE_INTERVAL_SECONDS = 20.0

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        persist: bool = True,
        db_path=None,
    ) -> None:
        self._clock = clock
        self._persist = bool(persist)
        self._db_path = db_path
        self._traits = dict(TRAIT_DEFAULTS)
        self._last_interaction = clock()
        self._last_save = 0.0
        self._dirty = False
        if self._persist:
            self._load()

    @property
    def traits(self) -> dict[str, float]:
        return dict(self._traits)

    def snapshot(self) -> dict:
        return {
            "traits": self.traits,
            "mood": self.mood_label(),
            "seconds_since_interaction": max(
                0.0, self._clock() - self._last_interaction
            ),
        }

    def mood_label(self) -> str:
        """Nhãn cảm xúc nền suy ra từ tính cách; luôn là nhãn hợp lệ.

        Thứ tự ưu tiên tạo ra nhiều sắc thái nhân vật khác nhau thay vì chỉ
        xoay quanh vài nhãn trung tính:
        kiệt sức -> buồn -> làm nũng -> tinh nghịch -> ngại ngùng -> nhớ nhung
        -> tò mò -> hào hứng -> vui.
        """
        energy = self._traits.get("energy", 0.7)
        mood = self._traits.get("mood", 0.6)
        playfulness = self._traits.get("playfulness", 0.6)
        curiosity = self._traits.get("curiosity", 0.6)
        affection = self._traits.get("affection", 0.6)
        shyness = self._traits.get("shyness", 0.4)
        coyness = self._traits.get("coyness", 0.6)

        if energy < 0.30:
            return "buon_ngu"
        if mood < 0.36:
            return "buon"
        if affection >= 0.74 and coyness >= 0.62 and energy >= 0.42:
            return "lam_nung"
        if playfulness >= 0.74 and mood >= 0.60:
            return "tinh_nghich"
        if affection >= 0.70 and shyness >= 0.58:
            return "ngai_ngung"
        if affection >= 0.68 and mood < 0.55:
            return "nho_nho"
        if curiosity >= 0.76:
            return "to_mo"
        if mood >= 0.70 and energy >= 0.66:
            return "hao_hung"
        if mood >= 0.58:
            return "vui"
        return "binh_thuong"

    def mood_style_hint(self) -> str:
        """Cụm mô tả ngắn cho tâm trạng hiện tại (dùng trong prompt LLM)."""
        label = self.mood_label()
        return {
            "buon_ngu": "đang buồn ngủ, nói ngắn và dịu hơn",
            "buon": "đang hơi lắng xuống, nói nhẹ và chậm",
            "lam_nung": "đang làm nũng, dễ thương, hơi phụng phịu",
            "tinh_nghich": "đang tinh nghịch, thích trêu nhẹ",
            "ngai_ngung": "đang ngại ngùng, bối rối nhẹ",
            "nho_nho": "đang nhớ người dùng, hơi phụng phịu nhưng không bi lụy",
            "to_mo": "đang tò mò, muốn hỏi thêm",
            "hao_hung": "đang hào hứng, tràn năng lượng",
            "vui": "đang vui vẻ, thân thiện",
        }.get(label, "đang thoải mái, tự nhiên")

    def expressiveness(self) -> float:
        """Mức biểu cảm 0..1 dùng cho intensity của action.

        Chỉ đọc tính cách hiện tại, không random; giúp animation và lời nói
        cùng một cường độ thay vì luôn luôn 0.6.
        """
        energy = self._traits.get("energy", 0.7)
        playfulness = self._traits.get("playfulness", 0.6)
        affection = self._traits.get("affection", 0.6)
        value = 0.34 + 0.38 * energy + 0.18 * playfulness + 0.10 * affection
        return max(0.35, min(1.0, value))

    def style_hint(self) -> str:
        """Câu gợi ý ngắn đưa vào system prompt; không lộ số liệu."""
        curiosity = self._traits["curiosity"]
        playfulness = self._traits["playfulness"]
        calm = self._traits.get("calm", 0.64)
        caring = self._traits.get("caring", 0.72)
        analytical = self._traits.get("analytical", 0.65)
        assertive = self._traits.get("assertive", 0.62)
        energy = self._traits["energy"]
        affection = self._traits["affection"]
        shyness = self._traits["shyness"]
        coyness = self._traits["coyness"]

        parts: list[str] = [self.mood_style_hint()]
        if playfulness >= 0.74:
            parts.append("trêu nhẹ và tinh nghịch đúng lúc")
        elif playfulness <= 0.55:
            parts.append("nghiêm túc nhẹ, ít đùa")
        if curiosity >= 0.76:
            parts.append("hỏi thêm một câu tò mò, cụ thể")
        if calm >= 0.70:
            parts.append("giữ giọng điềm tĩnh, rõ ràng")
        if caring >= 0.72:
            parts.append("quan tâm chân thành nhưng không tạo áp lực hay phụ thuộc")
        if analytical >= 0.70:
            parts.append("phân tích logic, mạch lạc trước khi kết luận")
        if assertive >= 0.68:
            parts.append("thẳng thắn phản biện có căn cứ khi người dùng nhầm, không đồng ý mù quáng")
        if energy >= 0.78:
            parts.append("nói với năng lượng cao")
        elif energy <= 0.45:
            parts.append("nói chậm, dịu và ngắn hơn")
        if affection >= 0.78:
            parts.append("thể hiện sự thân thiết ấm áp")
        if shyness >= 0.65:
            parts.append("có thể hơi ngại nhẹ khi được khen")
        if coyness >= 0.72:
            parts.append("có thể làm nũng nhẹ nếu không khí thoải mái, không viết trong ngoặc")
        if not parts:
            return ""
        return "[PHONG CÁCH HIỆN TẠI] " + "; ".join(parts) + "."

    def configure_traits(
        self,
        overrides: dict[str, float],
        *,
        persist_now: bool = True,
    ) -> dict[str, float]:
        """Cập nhật mức độ các đặc điểm tính cách từ Settings và lưu bền vững."""
        if not isinstance(overrides, dict):
            return self.traits
        changed = False
        for name, raw_val in overrides.items():
            if name not in self._traits:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            low, high = TRAIT_BOUNDS[name]
            clamped = max(low, min(high, val))
            if abs(clamped - self._traits[name]) > 1e-6:
                self._traits[name] = clamped
                changed = True
        if changed:
            self._dirty = True
            if persist_now:
                self.save(force=True)
        return self.traits

    def note_interaction(self) -> None:
        self._last_interaction = self._clock()
        self._nudge("energy", 0.008)
        self._nudge("sociability", 0.004)

    def observe_user_message(self, text: str, reply: str = "") -> dict:
        """Cập nhật tính cách từ một lượt người dùng. Trả về delta đã áp."""
        raw = str(text or "")
        folded = _fold(raw)
        deltas = {name: 0.0 for name in self._traits}
        if not raw.strip():
            return deltas

        question = ("?" in raw) or any(cue in folded for cue in _CURIOUS_CUES)
        playful = any(cue in folded for cue in _PLAY_CUES)
        warm = any(cue in folded for cue in _WARM_CUES)
        sad = any(cue in folded for cue in _SAD_CUES)
        compliment = any(cue in folded for cue in _COMPLIMENT_CUES)
        teases_berry = any(cue in folded for cue in _TEASE_CUES)
        short = len(raw.strip()) <= 12
        long_text = len(raw.strip()) >= 90

        if question:
            deltas["curiosity"] += 0.020
            deltas["sociability"] += 0.008
        if playful:
            deltas["playfulness"] += 0.024
            deltas["mood"] += 0.012
            deltas["coyness"] += 0.008
        if warm:
            deltas["affection"] += 0.022
            deltas["mood"] += 0.010
            deltas["shyness"] += 0.010
            deltas["coyness"] += 0.006
        if compliment:
            deltas["mood"] += 0.018
            deltas["affection"] += 0.010
            deltas["shyness"] += 0.014
        if teases_berry:
            deltas["playfulness"] += 0.016
            deltas["coyness"] += 0.012
            deltas["mood"] += 0.006
        if sad:
            deltas["mood"] -= 0.030
            deltas["energy"] -= 0.018
            deltas["playfulness"] -= 0.010
            deltas["affection"] += 0.012
            deltas["coyness"] -= 0.006
        if short:
            deltas["sociability"] += 0.006
        if long_text:
            deltas["sociability"] += 0.014
            deltas["curiosity"] += 0.006
        if reply and not (question or playful or warm or sad):
            deltas["mood"] += 0.004

        applied = {}
        for name, delta in deltas.items():
            capped = max(-MAX_DELTA_PER_MESSAGE, min(MAX_DELTA_PER_MESSAGE, delta))
            if capped:
                self._nudge(name, capped)
            applied[name] = round(capped, 4)

        self._last_interaction = self._clock()
        self._dirty = True
        self.save()
        return applied

    def tick(self, dt_seconds: float, idle_seconds: float) -> None:
        """Hồi về mốc cân bằng. Không random, không gọi DB mỗi tick."""
        dt = max(0.0, min(5.0, float(dt_seconds or 0.0)))
        if dt <= 0.0:
            return

        if idle_seconds >= 45.0:
            self._nudge(
                "energy",
                -ENERGY_DRAIN_PER_SECOND * dt,
                floor=ENERGY_FLOOR,
            )
        else:
            self._nudge("energy", ENERGY_RECOVERY_PER_SECOND * dt)

        for name, baseline in TRAIT_DEFAULTS.items():
            if name == "energy":
                continue
            rate = (
                MOOD_REBALANCE_PER_SECOND if name == "mood" else REBALANCE_PER_SECOND
            )
            current = self._traits[name]
            if abs(current - baseline) <= 1e-6:
                continue
            step = rate * dt
            if current < baseline:
                self._nudge(name, min(step, baseline - current))
            else:
                self._nudge(name, -min(step, current - baseline))

        if idle_seconds >= 600.0:
            self._nudge("mood", -0.00020 * dt, floor=0.46)
            self._nudge("coyness", 0.00008 * dt)

    def _nudge(
        self,
        name: str,
        delta: float,
        *,
        floor: float | None = None,
    ) -> None:
        if name not in self._traits:
            return
        low, high = TRAIT_BOUNDS[name]
        if floor is not None:
            low = max(low, float(floor))
        self._traits[name] = max(low, min(high, self._traits[name] + float(delta)))

    def _db_target(self):
        from pathlib import Path

        return Path(self._db_path) if self._db_path else None

    def _connect(self):
        from . import db

        return db.connect(self._db_target())

    def _load(self) -> None:
        try:
            from . import db

            with db.write_transaction(self._db_target()) as conn:
                _ensure_schema(conn)
                conn.execute(
                    "INSERT OR IGNORE INTO berry_migrations(version, applied_at) "
                    "VALUES (1, ?)",
                    (datetime.now().isoformat(timespec="seconds"),),
                )
                row = conn.execute(
                    "SELECT traits_json FROM personality_state WHERE id = 1"
                ).fetchone()
            self._schema_ready = True
            if not row:
                return
            data = json.loads(row[0])
            if not isinstance(data, dict):
                return
            for name, default in TRAIT_DEFAULTS.items():
                value = data.get(name)
                if isinstance(value, (int, float)):
                    low, high = TRAIT_BOUNDS[name]
                    self._traits[name] = max(low, min(high, float(value)))
        except Exception:
            log.debug("Không nạp được personality state", exc_info=True)

    def save(self, force: bool = False) -> None:
        if not self._persist or not self._dirty:
            return
        now = self._clock()
        if not force and (now - self._last_save) < self.SAVE_INTERVAL_SECONDS:
            return
        try:
            import sqlite3
            from . import db

            payload = (
                json.dumps(self._traits, ensure_ascii=False),
                datetime.now().isoformat(timespec="seconds"),
            )
            sql = (
                "INSERT INTO personality_state(id, traits_json, updated_at) "
                "VALUES (1, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "traits_json = excluded.traits_json, "
                "updated_at = excluded.updated_at"
            )
            for attempt in range(2):
                try:
                    with db.write_transaction(self._db_target()) as conn:
                        if not getattr(self, "_schema_ready", False) or attempt > 0:
                            _ensure_schema(conn)
                            self._schema_ready = True
                        conn.execute(sql, payload)
                    break
                except sqlite3.OperationalError:
                    if attempt == 0:
                        self._schema_ready = False
                        continue
                    raise
            self._last_save = now
            self._dirty = False
        except Exception:
            log.debug("Không lưu được personality state", exc_info=True)


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS personality_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        traits_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS berry_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    )
    """,
)


def _ensure_schema(conn) -> None:
    for statement in _SCHEMA_STATEMENTS:
        conn.execute(statement)


_ENGINE: PersonalityEngine | None = None


def get_engine() -> PersonalityEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = PersonalityEngine()
    return _ENGINE
