#!/usr/bin/env python3
"""Đo overhead xử lý cảm xúc (không tính inference)."""
import sys
import timeit

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from core.llm import (
    detect_emotion_keywords,
    choose_emotion,
    parse_response,
    EMOTION_PATTERNS,
)

sample = "Mình vừa được điểm 10 môn Toán, vui quá, hihi chúc mừng mình nhé!"
reply = "Chúc mừng bạn nhé! Kết quả này thật tuyệt vời và xứng đáng."

N = 10000
t_kw = timeit.timeit(lambda: detect_emotion_keywords(sample), number=N) / N
t_choose = timeit.timeit(lambda: choose_emotion(sample, "buon", reply), number=N) / N
t_parse = timeit.timeit(lambda: parse_response("[vui] Chúc mừng nhé!"), number=N) / N

print("Emotion keywords count:", len(EMOTION_PATTERNS), "patterns")
print(f"detect_emotion_keywords : {t_kw*1e6:.1f} us/call")
print(f"choose_emotion          : {t_choose*1e6:.1f} us/call")
print(f"parse_response          : {t_parse*1e6:.1f} us/call")
print(f"Total per reply overhead: {(t_kw + t_choose + t_parse)*1e6:.1f} us "
      f"(~{(t_kw + t_choose + t_parse)*1000:.3f} ms)")
print("Note: LLM calls per message = 1 (không phát sinh call cảm xúc riêng)")
