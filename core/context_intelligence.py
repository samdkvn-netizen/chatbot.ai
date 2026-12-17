"""Bộ nhận biết ngữ cảnh, hội thoại thích ứng và trí tuệ cảm xúc mô phỏng.

Thiết kế:
- Thuần Python (không import Qt, không gọi thêm LLM, không đọc màn hình hay
  theo dõi ứng dụng bên ngoài).
- Khi độ tin cậy thấp -> rơi an toàn về ``GENERAL_CHAT`` / ``NEUTRAL``, không
  suy đoán quá mức và không kết luận chắc chắn trạng thái tâm lý từ một câu.
- Ánh xạ cảm xúc trực tiếp sang 33 biểu cảm hiện có trong ``face/screen_face.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .text_utils import fold_stripped as _fold


class ConversationContext(str, Enum):
    """6 loại ngữ cảnh hội thoại chính."""

    GENERAL_CHAT = "GENERAL_CHAT"
    LEARNING = "LEARNING"
    CODING = "CODING"
    WORK = "WORK"
    TASK_CONTINUATION = "TASK_CONTINUATION"
    CASUAL_IDLE = "CASUAL_IDLE"


class CommunicationSignal(str, Enum):
    """6 tín hiệu giao tiếp cảm xúc mô phỏng."""

    HAPPY = "HAPPY"
    SAD = "SAD"
    FRUSTRATED = "FRUSTRATED"
    ANGRY = "ANGRY"
    CURIOUS = "CURIOUS"
    NEUTRAL = "NEUTRAL"


_WORD_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)
_QUOTED_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\u201c[^\u201d]*\u201d')
_META_CUES = (
    "dinh nghia", "la gi", "khai niem", "trong tam ly", "nghia la",
    "definition", "meaning of", "concept of", "dich cau", "translate",
)


_STOPWORDS = frozenset(
    {
        "hom", "nay", "ngay", "mai", "qua", "minh", "ban", "cua", "cho", "voi",
        "nhu", "khi", "thi", "nay", "kia", "mot", "hai", "nhieu", "hon", "rat",
        "nhe", "nha", "roi", "chua", "dang", "khong", "duoc", "lam", "xong",
        "vua", "that", "dep", "met", "vui", "buon", "troi", "cung", "nhung",
        "van", "day", "the", "nao", "sao", "nua", "chut", "thoi", "nhe", "nhi",
        "gio", "nay", "luc", "sau", "truoc", "het", "tat", "moi", "biet", "noi",
    }
)


def _tokens(text: str) -> set[str]:
    return {
        w
        for w in _WORD_RE.findall(_fold(text))
        if len(w) >= 3 and w not in _STOPWORDS
    }



_CODING_CUES = (
    "python", "javascript", "typescript", "sqlite", "sql", "pyside6", "qt",
    "code", "bug", "debug", "loi", "traceback", "exception", "function",
    "ham ", "class ", "api", "git", "github", "docker", "regex", "json",
    "unittest", "refactor", "compile", "syntax", "import", "pip", "html", "css",
)
_LEARNING_CUES = (
    "hoc ", "on thi", "giai thich", "la gi", "khai niem", "cong thuc",
    "bai tap", "de thi", "vi du", "so sanh", "tai sao", "nguyen ly",
    "explain", "learn", "tutorial", "study", "how does", "what is",
)
_WORK_CUES = (
    "du an", "project", "deadline", "bao cao", "report", "hop ", "meeting",
    "ke hoach", "plan", "email", "khach hang", "slide", "cong viec",
    "nhiem vu", "task", "lich lam", "sprint", "roadmap", "excel",
)
_CONTINUATION_CUES = (
    "tiep tuc", "lam tiep", "tiep theo", "buoc tiep", "phan tiep",
    "cai do", "viec do", "nhiem vu cu", "dang do", "continue", "next step",
    "quay lai viec", "con do",
)
_CASUAL_CUES = (
    "chao", "hello", "hi ", "alo", "hey", "dang lam gi", "chan qua",
    "choi gi", "ke chuyen", "do vui", "tro chuyen", "noi chuyen",
    "hom nay the nao", "an com chua", "ngu ngon",
)
_FOLLOWUP_CUES = (
    "tiep di", "tiep theo", "con gi nua", "no ", "cai do", "viec do",
    "cu the hon", "vi du them", "sao vay", "tai sao vay", "why", "and then",
)
_VAGUE_PATTERNS = (
    re.compile(
        r"^(?:sua|lam|xu ly|kiem tra|fix|help)\s+(?:giup|dum|cho)?\s*(?:minh|toi)?"
        r"\s*(?:cai nay|cai do|no)?\s*(?:di|nhe|nha)?[.!?]*$"
    ),
    re.compile(r"^(?:giup minh|help me|lam sao bay gio|sao the)[.!?]*$"),
)

_CONFIDENCE_THRESHOLD = 0.45


@dataclass(frozen=True)
class ContextAnalysis:
    context: ConversationContext
    confidence: float
    topic_changed: bool = False
    is_followup: bool = False
    needs_clarification: bool = False
    suggested_length: str = "medium"
    active_task_hint: str = ""
    prompt_hint: str = ""


class ContextIntelligence:
    """Theo dõi ngữ cảnh hội thoại qua nhiều lượt (thuần Python, nhẹ)."""

    def __init__(self) -> None:
        self._current_context = ConversationContext.GENERAL_CHAT
        self._topic_tokens: set[str] = set()
        self._turn_count = 0

    @property
    def current_context(self) -> ConversationContext:
        return self._current_context

    def reset(self) -> None:
        self._current_context = ConversationContext.GENERAL_CHAT
        self._topic_tokens = set()
        self._turn_count = 0

    def analyze(
        self,
        user_text: str,
        history: list[dict] | None = None,
        *,
        active_tasks: list[dict] | None = None,
    ) -> ContextAnalysis:
        """Phân loại ngữ cảnh, phát hiện nối tiếp/chuyển chủ đề và gợi ý độ dài."""
        raw = str(user_text or "").strip()
        folded = _fold(raw)
        cur_tokens = _tokens(raw)
        history = history or []
        active_tasks = active_tasks or []

        if not folded:
            return ContextAnalysis(
                context=ConversationContext.GENERAL_CHAT,
                confidence=0.0,
                suggested_length="short",
            )

        is_followup = any(
            re.search(rf"(?<!\w){re.escape(c.strip())}(?!\w)", folded)
            for c in _FOLLOWUP_CUES
        )
        prev_tokens = set(self._topic_tokens)
        if not prev_tokens and history:
            for turn in reversed(history[-6:]):
                if isinstance(turn, dict) and turn.get("role") == "user":
                    prev_tokens = _tokens(str(turn.get("content") or ""))
                    if prev_tokens:
                        break
        overlap = len(cur_tokens & prev_tokens)
        topic_changed = bool(
            prev_tokens and cur_tokens and not is_followup and overlap == 0 and len(cur_tokens) >= 2
        )

        scores: dict[ConversationContext, float] = {
            ConversationContext.CODING: self._score_cues(folded, _CODING_CUES),
            ConversationContext.LEARNING: self._score_cues(folded, _LEARNING_CUES),
            ConversationContext.WORK: self._score_cues(folded, _WORK_CUES),
            ConversationContext.TASK_CONTINUATION: self._score_cues(folded, _CONTINUATION_CUES),
            ConversationContext.CASUAL_IDLE: self._score_cues(folded, _CASUAL_CUES),
        }

        has_task_intent = (
            scores[ConversationContext.TASK_CONTINUATION] >= 0.45
            or scores[ConversationContext.WORK] >= 0.45
            or scores[ConversationContext.CODING] >= 0.45
        )
        matched_task = ""
        for task in active_tasks[:5]:
            t_content = str(task.get("content") or "").strip()
            if not t_content:
                continue
            t_tokens = _tokens(t_content)
            shared_task_tokens = cur_tokens & t_tokens
            if len(shared_task_tokens) >= 2 or (
                len(shared_task_tokens) >= 1 and has_task_intent
            ):
                scores[ConversationContext.TASK_CONTINUATION] += 0.55
                matched_task = t_content
                break
        if (
            not matched_task
            and active_tasks
            and scores[ConversationContext.TASK_CONTINUATION] >= 0.45
        ):
            matched_task = str(active_tasks[0].get("content") or "").strip()

        best_ctx, best_score = max(scores.items(), key=lambda kv: kv[1])

        if best_score < _CONFIDENCE_THRESHOLD:
            if is_followup and self._current_context != ConversationContext.GENERAL_CHAT:
                best_ctx = self._current_context
                best_score = 0.55
            else:
                best_ctx = ConversationContext.GENERAL_CHAT

        needs_clarification = (
            not history
            and not matched_task
            and any(pat.match(folded) for pat in _VAGUE_PATTERNS)
        )

        if best_ctx in (ConversationContext.CODING, ConversationContext.LEARNING):
            suggested_length = "detailed"
        elif best_ctx == ConversationContext.CASUAL_IDLE or len(folded) <= 18:
            suggested_length = "short"
        else:
            suggested_length = "medium"

        self._turn_count += 1
        self._current_context = best_ctx
        if cur_tokens:
            self._topic_tokens = cur_tokens if topic_changed else (self._topic_tokens | cur_tokens)
            if len(self._topic_tokens) > 24:
                self._topic_tokens = set(cur_tokens)

        hint_parts: list[str] = [f"[NGỮ CẢNH: {best_ctx.value}]"]
        if best_ctx == ConversationContext.CODING:
            hint_parts.append("Trả lời chính xác kỹ thuật, ưu tiên mã nguồn/bước sửa rõ ràng.")
        elif best_ctx == ConversationContext.LEARNING:
            hint_parts.append("Giải thích dễ hiểu, có ví dụ ngắn gọn, không bịa kiến thức.")
        elif best_ctx == ConversationContext.WORK:
            hint_parts.append("Trả lời có cấu trúc, thực tế và bám sát công việc.")
        elif best_ctx == ConversationContext.TASK_CONTINUATION and matched_task:
            hint_parts.append(
                f"Người dùng có thể muốn tiếp tục nhiệm vụ đang mở: \"{matched_task[:120]}\"."
            )
        if needs_clarification:
            hint_parts.append("Thiếu ngữ cảnh quan trọng: hỏi lại ngắn gọn 1 câu để làm rõ trước khi đoán.")
        elif suggested_length == "short":
            hint_parts.append("Phản hồi ngắn gọn, tự nhiên 1-2 câu.")

        return ContextAnalysis(
            context=best_ctx,
            confidence=round(min(1.0, best_score), 2),
            topic_changed=topic_changed,
            is_followup=is_followup,
            needs_clarification=needs_clarification,
            suggested_length=suggested_length,
            active_task_hint=matched_task[:160],
            prompt_hint=" ".join(hint_parts),
        )

    @staticmethod
    def _score_cues(folded: str, cues: tuple[str, ...]) -> float:
        hits = 0
        for cue in cues:
            clean = cue.strip()
            if " " in clean:
                if clean in folded:
                    hits += 1
            else:
                if re.search(rf"(?<!\w){re.escape(clean)}(?!\w)", folded):
                    hits += 1
        if hits <= 0:
            return 0.0
        if hits == 1:
            return 0.50
        if hits == 2:
            return 0.78
        return 0.92



_EMOTION_CUES: dict[CommunicationSignal, tuple[str, ...]] = {
    CommunicationSignal.HAPPY: (
        "vui qua", "tuyet voi", "hanh phuc", "thanh cong", "dau roi",
        "xong roi", "cam on", "haha", "hihi", "awesome", "happy", "great",
    ),
    CommunicationSignal.SAD: (
        "buon qua", "chan qua", "met moi", "co don", "that vong", "khoc",
        "nan qua", "dau long", "khong vui", "sad", "depressed", "lonely",
    ),
    CommunicationSignal.FRUSTRATED: (
        "buc minh", "kho chiu", "khong chay", "loi mai", "bo tay", "nan ghe",
        "stress", "ap luc", "khong hieu noi", "frustrated", "stuck", "annoying",
    ),
    CommunicationSignal.ANGRY: (
        "tuc gian", "tuc qua", "dien tiet", "uc che", "cay cu", "qua dang",
        "gian du", "angry", "furious", "mad", "pissed",
    ),
    CommunicationSignal.CURIOUS: (
        "tai sao", "vi sao", "nhu the nao", "la gi", "to mo", "thu vi",
        "giai thich", "curious", "wonder", "how does", "why",
    ),
}

SIGNAL_TO_EXPRESSION: dict[CommunicationSignal, str] = {
    CommunicationSignal.HAPPY: "vui",
    CommunicationSignal.SAD: "quan_tam",
    CommunicationSignal.FRUSTRATED: "quan_tam",
    CommunicationSignal.ANGRY: "binh",
    CommunicationSignal.CURIOUS: "to_mo",
    CommunicationSignal.NEUTRAL: "binh_thuong",
}

SIGNAL_TONE_HINTS: dict[CommunicationSignal, str] = {
    CommunicationSignal.HAPPY: "Chia sẻ niềm vui tự nhiên, không phóng đại.",
    CommunicationSignal.SAD: "Giọng dịu dàng, lắng nghe, không sáo rỗng và không tạo cảm giác phụ thuộc.",
    CommunicationSignal.FRUSTRATED: "Bình tĩnh, đồng cảm nhẹ và tập trung tháo gỡ vấn đề từng bước.",
    CommunicationSignal.ANGRY: "Giữ bình tĩnh, tôn trọng, không đổ lỗi và không đôi co.",
    CommunicationSignal.CURIOUS: "Gợi mở rõ ràng, hào hứng vừa phải và chính xác.",
    CommunicationSignal.NEUTRAL: "",
}


@dataclass(frozen=True)
class EmotionAnalysis:
    signal: CommunicationSignal
    confidence: float
    expression: str
    tone_hint: str
    is_uncertain: bool


def analyze_communication_emotion(
    user_text: str,
    history: list[dict] | None = None,
) -> EmotionAnalysis:
    """Phân tích tín hiệu cảm xúc mô phỏng (cẩn trọng, rơi về NEUTRAL khi chưa rõ).

    Không kết luận chắc chắn trạng thái tâm lý từ một câu mơ hồ, trích dẫn
    hoặc câu học thuật.
    """
    raw = str(user_text or "").strip()
    if not raw:
        return EmotionAnalysis(
            signal=CommunicationSignal.NEUTRAL,
            confidence=0.0,
            expression="binh_thuong",
            tone_hint="",
            is_uncertain=True,
        )

    stripped = _QUOTED_RE.sub(" ", raw)
    folded = _fold(stripped)
    if not folded or any(meta in folded for meta in _META_CUES):
        return EmotionAnalysis(
            signal=CommunicationSignal.NEUTRAL,
            confidence=0.0,
            expression="binh_thuong",
            tone_hint="",
            is_uncertain=True,
        )

    best_signal = CommunicationSignal.NEUTRAL
    best_score = 0.0
    for sig, cues in _EMOTION_CUES.items():
        hits = 0
        for cue in cues:
            if " " in cue:
                if cue in folded:
                    hits += 1
            elif re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", folded):
                hits += 1
        if sig == CommunicationSignal.CURIOUS and "?" in stripped and hits == 0:
            hits = 1
            score = 0.48
        else:
            score = 0.0 if hits == 0 else (0.55 if hits == 1 else 0.80)
        if score > best_score:
            best_score = score
            best_signal = sig

    if best_score < _CONFIDENCE_THRESHOLD:
        return EmotionAnalysis(
            signal=CommunicationSignal.NEUTRAL,
            confidence=round(best_score, 2),
            expression="binh_thuong",
            tone_hint="",
            is_uncertain=True,
        )

    is_uncertain = best_score < 0.75
    return EmotionAnalysis(
        signal=best_signal,
        confidence=round(best_score, 2),
        expression=SIGNAL_TO_EXPRESSION[best_signal],
        tone_hint=SIGNAL_TONE_HINTS[best_signal],
        is_uncertain=is_uncertain,
    )



_CORRECTION_CUES = (
    "khong phai y minh", "y minh la", "khong phai vay", "khong phai the",
    "hieu nham roi", "minh khong noi the", "khong y minh", "nham roi",
)
_DISAGREE_CUES = (
    "khong dong y", "sai roi", "chua chac", "minh nghi khac", "khong dung dau",
    "khong han", "khong phai dau", "ban nham", "khong hop ly",
)
_JOKE_CUES = (
    "nguoi ngoai hanh tinh", "hoa thanh", "bien thanh", "dua thoi", "treu day",
    "chem gio", "haha", "hihi", "hehe", "cuoi chet", "hai qua", "sieu nhan",
)
_SARCASM_CUES = (
    "tuyet voi ghe", "gioi qua ha", "hay that day", "chac chan roi...",
    "qua dinh luon a", "oi gioi oi", "tuyet voi qua nhi", "mien che luon",
)
_INDIRECT_WEATHER_ENV_CUES = (
    "nong that day", "nong qua", "lanh qua", "troi mua", "oi buc", "mat me qua",
    "mua mai", "nang gat", "ket xe qua", "doi bung qua", "buon ngu qua",
)
_AMBIGUOUS_PRONOUN_CUES = (
    "cai kia", "nguoi do", "chuyen do", "no", "cai do",
)
_REACTION_ONLY_CUES = (
    "the a", "vay a", "that a", "u", "um", "ok", "oke", "haizz", "haiz",
    "a", "o", "uh", "uhm", "roi sao", "vay con ban",
)


@dataclass(frozen=True)
class PragmaticAnalysis:
    """Phân tích ngữ dụng nhẹ (thuần Python) để Berry hiểu hàm ý & tham chiếu."""

    is_elliptical: bool = False
    is_correction: bool = False
    is_disagreement: bool = False
    is_joke: bool = False
    is_sarcasm: bool = False
    is_indirect: bool = False
    is_minimal_signal: bool = False
    is_ambiguous_reference: bool = False
    referent_hint: str = ""
    prompt_hint: str = ""


def _has_phrase(folded: str, cues: tuple[str, ...]) -> bool:
    for cue in cues:
        clean = cue.strip()
        if not clean:
            continue
        if " " in clean:
            if clean in folded:
                return True
        else:
            if re.search(rf"(?<!\w){re.escape(clean)}(?!\w)", folded):
                return True
    return False


def analyze_pragmatics(
    user_text: str,
    history: list[dict] | None = None,
) -> PragmaticAnalysis:
    """Nhận biết câu rút gọn, đính chính, đùa/mỉa mai, bất đồng, hàm ý và tham chiếu mơ hồ."""
    raw = str(user_text or "").strip()
    folded = _fold(raw)
    history = history or []

    last_user = ""
    last_assistant = ""
    for turn in reversed(history[-6:]):
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant" and not last_assistant:
            last_assistant = content
        elif role == "user" and not last_user:
            last_user = content
        if last_user and last_assistant:
            break

    words = _WORD_RE.findall(folded)
    is_emoji_only = bool(raw) and len(words) == 0
    is_minimal = is_emoji_only or len(words) <= 2 or folded in _REACTION_ONLY_CUES

    is_elliptical = bool(
        last_assistant
        and "?" in last_assistant
        and 1 <= len(words) <= 5
        and not is_emoji_only
        and folded not in ("khong", "thoi", "dung", "bo di")
    )
    is_correction = _has_phrase(folded, _CORRECTION_CUES)
    is_disagreement = _has_phrase(folded, _DISAGREE_CUES)
    is_joke = _has_phrase(folded, _JOKE_CUES) or any(e in raw for e in ("😂", "🤣", "😜", "😆"))
    is_sarcasm = _has_phrase(folded, _SARCASM_CUES) or (
        ("..." in raw or "🙄" in raw or "😒" in raw)
        and any(k in folded for k in ("tuyet", "gioi", "hay", "tot qua", "chan"))
    )
    is_indirect = _has_phrase(folded, _INDIRECT_WEATHER_ENV_CUES) and "?" not in raw
    is_ambiguous_reference = bool(
        not last_user
        and not last_assistant
        and _has_phrase(folded, _AMBIGUOUS_PRONOUN_CUES)
    )

    referent = ""
    if is_elliptical and last_user:
        referent = last_user[:120].replace("\n", " ")

    hints: list[str] = []
    if is_correction:
        hints.append(
            "[ĐÍNH CHÍNH] Người dùng vừa sửa lại ý; tiếp nhận tự nhiên, điều chỉnh theo ý mới ngay, không biện minh dài dòng."
        )
    elif is_elliptical and referent:
        hints.append(
            f'[THAM CHIẾU] Câu ngắn này đang trả lời trực tiếp cho câu hỏi vừa rồi về "{referent}"; bám đúng đối tượng đó, không hỏi lại từ đầu.'
        )
    elif is_ambiguous_reference:
        hints.append(
            "[THAM CHIẾU MƠ HỒ] Chưa đủ ngữ cảnh để chắc chắn người dùng đang nhắc tới đối tượng nào; hỏi lại ngắn gọn, tự nhiên 1 câu."
        )
    if is_sarcasm:
        hints.append(
            "[HÀM Ý] Câu này có thể mang sắc thái mỉa mai hoặc nói ngược; đọc theo ngữ cảnh trước khi đáp, đừng hiểu máy móc theo nghĩa đen."
        )
    elif is_joke:
        hints.append(
            "[ĐÙA VUI] Người dùng đang nói đùa/phóng đại; hưởng ứng hài hước hoặc trêu nhẹ lại, không giải thích theo nghĩa đen."
        )
    if is_disagreement:
        hints.append(
            "[QUAN ĐIỂM] Người dùng chưa đồng ý; giữ thái độ tôn trọng, nêu lý do rõ ràng cho góc nhìn của mình hoặc thừa nhận điểm hợp lý của bạn, không đồng tình máy móc."
        )
    if is_indirect:
        hints.append(
            "[CÂU GIÁN TIẾP] Đây là lời nhận xét/cảm thán đời thường; phản hồi đồng điệu tự nhiên, không định nghĩa hay giảng giải sách vở."
        )
    if is_emoji_only:
        hints.append(
            "[PHẢN ỨNG NGẮN] Người dùng chỉ gửi biểu tượng cảm xúc; đáp lại ngắn gọn 1 câu tự nhiên theo mạch vừa rồi."
        )

    return PragmaticAnalysis(
        is_elliptical=is_elliptical,
        is_correction=is_correction,
        is_disagreement=is_disagreement,
        is_joke=is_joke,
        is_sarcasm=is_sarcasm,
        is_indirect=is_indirect,
        is_minimal_signal=is_minimal,
        is_ambiguous_reference=is_ambiguous_reference,
        referent_hint=referent,
        prompt_hint=" ".join(hints),
    )
