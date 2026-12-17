#!/usr/bin/env python3
"""Test logic nhận diện cảm xúc, không cần gọi Ollama."""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from core.llm import (
    parse_response,
    detect_emotion_keywords,
    choose_emotion,
    VALID_EMOTIONS,
)
from berry_app import EMOTION_MAP
from face.screen_face import EXPRESSIONS, DEFAULT

print("=" * 60)
print("TEST parse_response (nhãn hợp lệ)")
print("=" * 60)
cases = [
    ("[vui] Chúc mừng bạn nhé!", "vui", "Chúc mừng bạn nhé!"),
    ("[buon] Mình xin lỗi vì chuyện đó.", "buon", "Mình xin lỗi vì chuyện đó."),
    ("[quan_tam] Bạn nghỉ ngơi nhé.", "quan_tam", "Bạn nghỉ ngơi nhé."),
    ("[tinh_nghich] Haha bạn bị lừa rồi!", "tinh_nghich", "Haha bạn bị lừa rồi!"),
    ("[ngac_nhien] Thật sao?", "ngac_nhien", "Thật sao?"),
    ("[lo_lang] Bạn cẩn thận nhé.", "lo_lang", "Bạn cẩn thận nhé."),
    ("[dang_nghi] Để mình xem lại.", "dang_nghi", "Để mình xem lại."),
    ("[buon_ngu] Khuya rồi, ngủ đi nha.", "buon_ngu", "Khuya rồi, ngủ đi nha."),
    ("[xyz_la] Nội dung bình thường.", "binh_thuong", "Nội dung bình thường."),
    ("Chào bạn, hôm nay thế nào?", "binh_thuong", "Chào bạn, hôm nay thế nào?"),
    ("[  VUI  ] Tuyệt vời!", "vui", "Tuyệt vời!"),
]

all_ok = True
for raw, exp_emo, exp_text in cases:
    emo, text = parse_response(raw)
    ok = (emo == exp_emo and text == exp_text)
    all_ok = all_ok and ok
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] raw={raw!r:50s} -> ({emo!r}, {text!r})")
    if not ok:
        print(f"        expected ({exp_emo!r}, {exp_text!r})")

print()
print("=" * 60)
print("TEST detect_emotion_keywords")
print("=" * 60)
kw_cases = [
    ("Mình vui quá hôm nay được điểm cao", "hao_hung"),
    ("Hôm nay vui quá", "vui"),
    ("Mình buồn quá, thất vọng ghê", "buon"),
    ("Bạn ổn không, mình lo cho bạn", "quan_tam"),
    ("Hihi mình trêu bạn tí thôi", "tinh_nghich"),
    ("Ôi thật sao, bất ngờ quá", "ngac_nhien"),
    ("Chuyện này nguy hiểm, mình lo lắng", "lo_lang"),
    ("Khuya rồi, mình buồn ngủ", "buon_ngu"),
    ("Thời tiết hôm nay bình thường", None),
]
for text, exp in kw_cases:
    got = detect_emotion_keywords(text)
    ok = (got == exp)
    all_ok = all_ok and ok
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {text!r:45s} -> {got!r} (expected {exp!r})")

print()
print("=" * 60)
print("TEST choose_emotion (coordinator)")
print("=" * 60)
choose_cases = [
    ("Mình được điểm 10, vui quá!", "buon",
     "Chúc mừng bạn nhé, tuyệt vời!", "vui"),
    ("Mình chia tay rồi, buồn lắm.", "buon",
     "Mình rất tiếc vì chuyện đó.", "quan_tam"),
    ("Mai thi rồi mình lo quá.", "lo_lang",
     "Bạn đừng lo, mình tin bạn làm được.", "quan_tam"),
    ("Hihi trêu bạn tí thôi.", "tinh_nghich",
     "Haha bạn bị lừa rồi!", "tinh_nghich"),
    ("Hôm nay là thứ mấy vậy?", "buon",
     "Mình chưa có thông tin ngày chính xác.", "binh_thuong"),
    ("Bạn có thể giúp gì không?", "binh_thuong",
     "Mình có thể giúp bạn nhiều việc.", "binh_thuong"),
    ("Cho mình hỏi chút.", "emotion_sai",
     "Bạn cứ hỏi nhé.", "binh_thuong"),
    ("Ôi thật sao? Bất ngờ quá!", "ngac_nhien",
     "Đúng vậy đó, thật bất ngờ!", "ngac_nhien"),
]
for user_text, label, reply, exp in choose_cases:
    got = choose_emotion(user_text, label, reply)
    ok = (got == exp)
    all_ok = all_ok and ok
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] user={user_text!r:38s} label={label:12s} -> {got!r} (exp {exp!r})")

print()
print("=" * 60)
print("TEST EMOTION_MAP integrity")
print("=" * 60)
for emo, expr in EMOTION_MAP.items():
    ok = expr in EXPRESSIONS
    all_ok = all_ok and ok
    status = "OK" if ok else "MISSING"
    print(f"[{status}] {emo:14s} -> {expr:14s} {'(exists)' if ok else '(NOT in EXPRESSIONS)'}")

target = ["binh_thuong", "vui", "buon", "ngac_nhien", "lo_lang",
          "dang_nghi", "buon_ngu", "quan_tam", "tinh_nghich"]
print()
print("Target emotions coverage:")
for t in target:
    in_valid = t in VALID_EMOTIONS
    in_map = t in EMOTION_MAP
    ok = in_valid and in_map
    all_ok = all_ok and ok
    print(f"  {t:14s} VALID={in_valid} MAP={in_map}")

print()
print("ALL PASS" if all_ok else "SOME TESTS FAILED")
