#!/usr/bin/env python3
"""Test live nhận diện cảm xúc qua Ollama thật (không fake)."""
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from core.llm import ask_model, parse_response

prompts = [
    ("Mình vừa được điểm 10 môn Toán, vui quá!", "vui/positive"),
    ("Mình vừa chia tay người yêu, buồn lắm.", "buon/sad"),
    ("Bạn ơi mình hơi mệt, bạn ổn không?", "quan_tam/caring"),
    ("Hihi mình trêu bạn tí thôi, đừng giận nha.", "tinh_nghich/playful"),
    ("Hôm nay là thứ mấy vậy?", "neutral/question"),
]

print("=" * 70)
for text, tag in prompts:
    t0 = time.perf_counter()
    emo, reply = ask_model(text, [])
    dt = time.perf_counter() - t0
    leftover = reply.strip().startswith("[")
    print(f"PROMPT: {text}")
    print(f"  tag={tag}")
    print(f"  emotion={emo!r}  time={dt*1000:.0f}ms  leftover_label={leftover}")
    print(f"  reply={reply[:90]!r}")
    print("-" * 70)
print("DONE")
