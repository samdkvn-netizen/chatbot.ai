"""Chọn giọng điệu hội thoại cho Berry.

Đây là lớp ánh xạ **ngữ cảnh -> sắc thái diễn đạt**, không phải một hệ cảm
xúc mới. Mỗi tone trỏ tới một nhãn cảm xúc đã có trong hệ thống hiện tại
(``vui``, ``tinh_nghich``, ``quan_tam``, ``ngai_ngung``, ``to_mo``,
``dang_nghi``, ``buon_ngu``, ``hao_hung``, ``lam_nung``) nên khuôn mặt,
animation, TTS và bộ điều phối cảm xúc vẫn dùng chung một nguồn.

Module thuần Python, không gọi LLM và không import Qt. Nhờ vậy cả chat thường
(``core.llm``), chat chủ động (``core.dialogue``) và giao diện
(``berry_app``) đều dùng được cùng một cách chọn giọng.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .text_utils import fold_stripped as _fold


HAPPY = "HAPPY"
PLAYFUL = "PLAYFUL"
CUTE = "CUTE"
AFFECTIONATE = "AFFECTIONATE"
SHY = "SHY"
CURIOUS = "CURIOUS"
GENTLE = "GENTLE"
SERIOUS = "SERIOUS"
EMPATHETIC = "EMPATHETIC"
SLEEPY = "SLEEPY"
EXCITED = "EXCITED"

ALL_TONES = (
    HAPPY,
    PLAYFUL,
    CUTE,
    AFFECTIONATE,
    SHY,
    CURIOUS,
    GENTLE,
    SERIOUS,
    EMPATHETIC,
    SLEEPY,
    EXCITED,
)


_NO_EMOJI_TONES = frozenset({SERIOUS, EMPATHETIC})


@dataclass(frozen=True)
class ToneProfile:
    """Một cấu hình giọng điệu nhỏ, dùng lại cảm xúc/action hiện có."""

    name: str
    emotion: str
    intensity: float
    style: str
    length: str
    allow_question: bool = True
    allow_tease: bool = True
    task_mode: bool = False
    strong: bool = False

    def hint(self) -> str:
        """Câu gợi ý ngắn khi sắc thái thực sự rõ (strong/task_mode); chat thường để trống."""
        if not self.strong and not self.task_mode:
            return ""
        parts = [f"[GIỌNG ĐIỆU] {self.name}: {self.style}"]
        if self.length:
            parts.append(f"({self.length}).")
        if self.task_mode:
            parts.append("Giữ đúng dữ kiện lịch/giờ từ [DỮ LIỆU].")
        return " ".join(parts)

    def with_overrides(self, **kwargs) -> "ToneProfile":
        return replace(self, **kwargs)


_TONES: dict[str, ToneProfile] = {
    HAPPY: ToneProfile(
        HAPPY,
        "vui",
        0.68,
        "vui vẻ, hoạt bát nhưng tự nhiên; câu ngắn, không gồng.",
        "1-3 câu",
    ),
    PLAYFUL: ToneProfile(
        PLAYFUL,
        "tinh_nghich",
        0.78,
        "tinh nghịch, trêu nhẹ đúng lúc; không móc mỉa, không xúc phạm.",
        "1-3 câu",
        strong=True,
    ),
    CUTE: ToneProfile(
        CUTE,
        "lam_nung",
        0.62,
        "mềm mại, đáng yêu vừa phải; không lạm dụng từ thả thính.",
        "1-2 câu",
    ),
    AFFECTIONATE: ToneProfile(
        AFFECTIONATE,
        "quan_tam",
        0.6,
        "thân mật, ấm áp, quan tâm cụ thể vào điều người dùng vừa nói.",
        "1-3 câu",
        strong=True,
    ),
    SHY: ToneProfile(
        SHY,
        "ngai_ngung",
        0.56,
        "ngại ngùng nhẹ, có thể ngập ngừng tự nhiên; không diễn quá đà.",
        "1-2 câu",
        strong=True,
    ),
    CURIOUS: ToneProfile(
        CURIOUS,
        "to_mo",
        0.64,
        "tò mò thật sự, phản hồi tự nhiên điều vừa nghe; chỉ hỏi thêm nếu thật hợp ngữ cảnh.",
        "1-2 câu",
    ),
    GENTLE: ToneProfile(
        GENTLE,
        "quan_tam",
        0.5,
        "dịu dàng, ngắn gọn, ít đùa; lắng nghe nhiều hơn nói.",
        "ngắn, 1-2 câu",
        allow_question=False,
    ),
    SERIOUS: ToneProfile(
        SERIOUS,
        "dang_nghi",
        0.55,
        "rõ ràng, chính xác, tập trung vào nguyên nhân và cách xử lý; không đùa, không làm nũng.",
        "đủ ý nhưng không lan man",
        allow_question=False,
        allow_tease=False,
        task_mode=True,
        strong=True,
    ),
    EMPATHETIC: ToneProfile(
        EMPATHETIC,
        "quan_tam",
        0.52,
        "đồng cảm, lắng nghe thật sự, không biến mọi câu thành lời khuyên, không hỏi dồn.",
        "1-3 câu",
        allow_question=False,
        allow_tease=False,
        strong=True,
    ),
    SLEEPY: ToneProfile(
        SLEEPY,
        "buon_ngu",
        0.46,
        "chậm rãi, nhẹ và ngắn; không tạo áp lực phải trả lời.",
        "ngắn, 1-2 câu",
        strong=True,
    ),
    EXCITED: ToneProfile(
        EXCITED,
        "hao_hung",
        0.86,
        "hào hứng tự nhiên; khen cụ thể, không tâng bốc sáo rỗng.",
        "1-2 câu",
        strong=True,
    ),
}

_STATE_TO_TONE = {
    "CURIOUS": CURIOUS,
    "PLAYFUL": PLAYFUL,
    "SLEEPY": SLEEPY,
    "WAITING": GENTLE,
    "ACTIVE": HAPPY,
}


def tone_for_state(state: str | None) -> str:
    return _STATE_TO_TONE.get(str(state or "").upper(), HAPPY)


def profile_for_state(state: str | None) -> ToneProfile:
    return _TONES[tone_for_state(state)]


def profile(name: str | None) -> ToneProfile:
    return _TONES.get(str(name or "").upper(), _TONES[HAPPY])




def _cues(*items: str) -> tuple[str, ...]:
    return tuple(_fold(item) for item in items)


def _contains(folded: str, cue: str) -> bool:
    if not cue:
        return False
    return re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", folded) is not None


def _matches(folded: str, cues: tuple[str, ...]) -> bool:
    return any(_contains(folded, cue) for cue in cues)


_DISTRESS = _cues(
    "buồn", "mệt", "mệt mỏi", "mệt quá", "chán", "chán quá", "stress",
    "lo lắng", "lo quá", "cô đơn", "khóc", "thất vọng", "tệ quá",
    "không ổn", "áp lực", "căng thẳng", "suy sụp", "kiệt sức",
    "không vui", "tủi thân", "bất an", "hồi hộp", "sợ quá",
    "đau lòng", "hụt hẫng", "down", "buồn bã", "nản",
)

_SLEEPY_CUES = _cues(
    "buồn ngủ", "đi ngủ", "khuya", "ngáp", "thiếu ngủ", "ngủ gật",
    "mệt ngủ", "lim dim",
)

_TASK_CUES = _cues(
    "lập kế hoạch", "lên kế hoạch", "kế hoạch", "lịch học", "lịch làm",
    "thời gian biểu", "nhắc mình", "nhắc tôi", "nhắc nhở", "đặt lịch",
    "hẹn giờ", "hẹn lịch", "todo", "to-do", "công việc cần",
    "việc cần làm", "deadline", "hạn chót", "sắp xếp", "phân công",
    "tiến độ", "mục tiêu", "giúp mình lập", "giúp mình lên",
    "giúp mình sắp", "giúp mình tính", "giúp mình đặt", "mấy giờ",
    "bây giờ là", "hôm nay ngày", "lịch ngày mai", "việc ngày mai", "thứ mấy",
    "lịch tuần này", "việc tuần này", "kế hoạch tuần này", "quên sinh nhật",
)

_EXPLAIN_CUES = _cues(
    "giải thích", "hướng dẫn", "so sánh", "là gì", "ví dụ", "sửa lỗi",
    "cách hoạt động", "tại sao", "vì sao", "khác nhau", "giúp mình sửa",
    "chỉ mình cách",
)
_PROBLEM_CUES = _cues(
    "gặp vấn đề", "có vấn đề", "bị lỗi", "không chạy", "không hoạt động",
    "hỏng rồi", "trục trặc", "khắc phục", "xử lý lỗi", "lỗi này", "bị bug",
    "crash", "exception", "traceback",
)
_TECH_TOPICS = _cues(
    "code", "lập trình", "python", "sql", "debug", "api", "thuật toán", "lỗi",
)

_ACHIEVEMENT = _cues(
    "thành công", "thăng chức", "được điểm cao", "điểm cao", "thi đậu",
    "đậu rồi", "đậu môn", "qua môn", "pass môn", "đạt giải", "hoàn thành",
    "xong rồi", "làm xong", "được khen", "tăng lương", "trúng tuyển",
    "quá đỉnh", "tuyệt vời",
)

_PLAY_CUES = _cues(
    "hihi", "haha", "hehe", "đùa", "trêu", "ghẹo", "chọc", "tinh nghịch",
    "hóm hỉnh", "lém lỉnh", "=))", ":))", "^^",
)

_TEASE_WORDS = _cues(
    "ngốc", "ngu", "dở", "vô dụng", "xấu", "khùng", "điên", "vô tri",
    "máy móc", "nhạt", "khó chịu", "đáng ghét", "ghét", "chê",
)

_COMPLIMENT_WORDS = _cues(
    "đáng yêu", "dễ thương", "xinh", "giỏi", "thông minh", "tốt bụng",
    "tuyệt vời", "cute", "đỉnh", "dễ mến", "hay quá", "tốt quá",
)

_BERRY_SUBJECTS = _cues("berry", "bạn", "cậu", "mày", "mi", "bot", "máy")

_GREETING_CUES = _cues(
    "chào", "chào bạn", "chào berry", "hello", "hi", "hey", "alo",
    "good morning", "good evening", "berry ơi",
)

_END_CHAT_CUES = _cues(
    "thôi nhé", "thôi nha", "tạm biệt", "bye", "mình bận", "bận rồi",
    "để lúc khác", "lúc khác nói tiếp", "không nói nữa", "không muốn nói",
    "mình đi đây", "dừng ở đây", "nghỉ đây", "im lặng chút", "để yên mình",
    "dừng làm phiền", "đừng hỏi nữa",
)

_THANKS_CUES = _cues(
    "cảm ơn", "cám ơn", "thank", "biết ơn", "đội ơn", "cảm động",
)

_QUESTION_CUES = _cues(
    "tại sao", "vì sao", "thế nào", "như thế nào", "là gì", "cái gì",
    "ở đâu", "khi nào", "bao nhiêu", "ai",
)


def _is_sleepy(folded: str, emotion_cue: str | None) -> bool:
    if _matches(folded, _SLEEPY_CUES):
        return True
    return bool(emotion_cue == "buon_ngu" and not _matches(folded, _DISTRESS))


def _is_compliment(folded: str) -> bool:
    if not _matches(folded, _COMPLIMENT_WORDS):
        return False
    if _matches(folded, _BERRY_SUBJECTS):
        return True
    return len(folded) <= 30


def _is_tease(folded: str, original: str) -> bool:
    if not _matches(folded, _TEASE_WORDS):
        return False
    if _matches(folded, _BERRY_SUBJECTS):
        return True
    if _matches(folded, _PLAY_CUES):
        return True
    return len(folded) <= 24 and ("!" in original or "?" in original)


def _is_greeting(folded: str) -> bool:
    if not _matches(folded, _GREETING_CUES):
        return False
    return len(folded) <= 48


def _is_thanks(folded: str) -> bool:
    return _matches(folded, _THANKS_CUES)


def _is_playful(folded: str, emotion_cue: str | None) -> bool:
    return emotion_cue == "tinh_nghich" or _matches(folded, _PLAY_CUES)


def _is_short_reply(folded: str, history) -> bool:
    if not history:
        return False
    if not re.search(r"\w", folded, re.UNICODE):
        return False
    return len(folded) <= 12


def _looks_like_story(folded: str) -> bool:
    return len(folded) >= 90




def select_tone(
    user_text: str,
    history: list[dict] | None = None,
    *,
    quiet: bool = False,
    emotion_cue: str | None = None,
    hour: int | None = None,
) -> ToneProfile:
    """Chọn tone phù hợp ngữ cảnh.

    ``emotion_cue`` là kết quả ``detect_emotion_keywords`` (nếu caller đã có)
    để tránh quét từ khóa hai lần. ``hour`` chỉ dùng cho gợi ý khuya; không
    bắt buộc.
    """
    text = str(user_text or "").strip()
    folded = _fold(text)

    if quiet:
        return _TONES[GENTLE].with_overrides(
            style="yên lặng, gọn gàng; không hỏi thêm, không kéo dài.",
            length="1-2 câu",
        )

    if not folded:
        return _TONES[GENTLE]

    if _matches(folded, _END_CHAT_CUES):
        return _TONES[GENTLE].with_overrides(
            style="tôn trọng mong muốn dừng trò chuyện; đáp 1 câu ngắn gọn, ấm áp rồi dừng hẳn, không hỏi thêm, không níu kéo.",
            length="1 câu ngắn",
            allow_question=False,
            allow_tease=False,
            strong=False,
        )

    if _is_sleepy(folded, emotion_cue):
        return _TONES[SLEEPY]

    if emotion_cue in ("buon", "lo_lang") or _matches(folded, _DISTRESS):
        return _TONES[EMPATHETIC]

    if _matches(folded, _TASK_CUES):
        return _TONES[SERIOUS].with_overrides(
            style="rõ ràng, đúng dữ kiện, tập trung vào việc; không đùa.",
            length="ngắn, chính xác",
        )

    if (
        _matches(folded, _PROBLEM_CUES)
        or _matches(folded, _EXPLAIN_CUES)
        or (_matches(folded, _TECH_TOPICS) and "?" in text)
    ):
        return _TONES[SERIOUS].with_overrides(
            style="rõ ràng, chính xác, tập trung vào nguyên nhân và cách xử lý; không pha trò, không làm nũng.",
            length="đủ ý, có ví dụ ngắn nếu cần",
            task_mode=False,
        )

    if emotion_cue == "hao_hung" or _matches(folded, _ACHIEVEMENT):
        return _TONES[EXCITED]

    if _is_compliment(folded):
        return _TONES[SHY]

    if _is_tease(folded, text):
        return _TONES[PLAYFUL]

    if _is_thanks(folded):
        return _TONES[AFFECTIONATE]

    if emotion_cue == "lam_nung":
        return _TONES[CUTE].with_overrides(strong=True)
    if emotion_cue == "ngai_ngung":
        return _TONES[SHY]
    if emotion_cue == "nho_nho":
        return _TONES[AFFECTIONATE].with_overrides(strong=False)
    if emotion_cue == "vui_mung":
        return _TONES[EXCITED].with_overrides(strong=False)

    if _is_greeting(folded):
        return _TONES[HAPPY].with_overrides(
            style="chào ngắn gọn, tự nhiên như người quen; không nhắc tên Berry, không tự giới thiệu lại bản thân.",
            length="1-2 câu",
            strong=True,
        )

    if _is_playful(folded, emotion_cue):
        return _TONES[PLAYFUL]

    if _looks_like_story(folded):
        return _TONES[CURIOUS].with_overrides(
            style="đã nghe và phản hồi đúng điều vừa kể; hỏi tiếp một chi tiết cụ thể.",
            length="1-3 câu",
        )

    if (
        emotion_cue in ("to_mo", "ngac_nhien")
        or "?" in text
        or _matches(folded, _QUESTION_CUES)
    ):
        return _TONES[CURIOUS].with_overrides(length="ngắn, đúng trọng tâm")

    if _is_short_reply(folded, history):
        return _TONES[GENTLE]

    return _TONES[HAPPY]


def hint_for(
    user_text: str,
    history: list[dict] | None = None,
    *,
    quiet: bool = False,
    emotion_cue: str | None = None,
) -> str:
    """Tiện dụng cho caller chỉ cần câu gợi ý prompt."""
    return select_tone(
        user_text,
        history,
        quiet=quiet,
        emotion_cue=emotion_cue,
    ).hint()


def proactive_hint(state: str | None) -> str:
    """Gợi ý giọng cho chat chủ động theo trạng thái hiện có."""
    return profile_for_state(state).hint()
