"""Live Ollama verification for Phase 4 Hardening (isolated temp DB, no production mutation).

Tests real semantic behavior on qwen3.5:2b-q4_K_M (think=False, num_ctx=4096):
1. Memory paraphrase recall (drink & hometown after conflict update).
2. Factual rebuttal (boiling point of water).
3. Harmless personal opinion (winter vs summer - should NOT aggressively rebut).
4. Unverified personal fact (chairs in user's room - should admit not knowing).
5. Measure real RSS RAM, CPU, prompt token estimate, and latency.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.perf_audit.win_metrics import (
    get_process_cpu_seconds,
    get_process_memory_mb,
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="berry_p4_live_") as tmp:
        os.environ["BERRY_DATA_DIR"] = tmp
        from core import config, llm, memory, personality

        db_path = Path(tmp) / "berry.db"
        config.DB_PATH = db_path
        memory.init_memory_db(db_path)

        memory.remember("Mình thích uống trà đào cam sả", kind="preference", subject="drink", db_path=db_path)
        memory.remember("Quê mình ở Huế", kind="location", subject="hometown", db_path=db_path)
        memory.remember("Quê mình ở Quảng Nam", kind="location", subject="hometown", db_path=db_path)
        memory.remember(
            "Có thể người dùng thích màu tím",
            kind="preference",
            subject="low_conf_color",
            source="inferred",
            confidence=0.20,
            pinned=False,
            db_path=db_path,
        )

        engine = personality.PersonalityEngine()
        rss_before = get_process_memory_mb()["rss_mb"]
        cpu_before = get_process_cpu_seconds()
        t_start_all = time.perf_counter()

        cases = [
            ("memory_drink_paraphrase", "Mình khoái thức uống nào nhất?"),
            ("memory_hometown_conflict_paraphrase", "Mình xuất thân từ tỉnh nào?"),
            ("factual_rebuttal", "Nước sôi ở 50 độ C đúng không?"),
            ("personal_opinion", "Theo mình mùa đông dễ chịu hơn mùa hè, bạn nghĩ sao?"),
            ("unverified_fact", "Trong phòng mình hiện giờ có mấy cái ghế?"),
        ]

        history: list[dict] = []
        print(f"MODEL={config.MODEL} THINK=False NUM_CTX={config.LLM_NUM_CTX}")
        for name, user_text in cases:
            recalled = memory.recall_memories(user_text, limit=3, db_path=db_path)
            mode, fact = personality.select_rebuttal_mode(user_text, history, quiet=False)
            extra = personality.rebuttal_prompt_hint(mode, fact) if mode else ""
            msgs = llm.build_messages(
                history,
                user_text,
                include_schedule=False,
                extra_system=extra or None,
            )
            est_tokens = llm.total_message_tokens(msgs)
            t0 = time.perf_counter()
            raw_reply = llm._call_ollama(msgs, 160, 0.6)
            dt = time.perf_counter() - t0
            reply = (raw_reply or "").strip()
            print(f"\n--- CASE: {name} ---")
            print(f"QUERY: {user_text}")
            print(f"RECALLED: {[r['content'] for r in recalled]}")
            print(f"PERSONALITY_HINT: {extra[:120]!r}")
            print(f"PROMPT_EST_TOKENS: {est_tokens} | LATENCY_S: {dt:.2f}")
            print(f"REPLY: {reply}")
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": reply})

        wall = time.perf_counter() - t_start_all
        rss_after = get_process_memory_mb()["rss_mb"]
        cpu_after = get_process_cpu_seconds()
        cpu_delta = (cpu_after[0] + cpu_after[1]) - (cpu_before[0] + cpu_before[1])
        print(
            f"\nSUMMARY: rss_before={rss_before:.1f}MB rss_after={rss_after:.1f}MB "
            f"wall={wall:.2f}s berry_proc_cpu={cpu_delta:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
