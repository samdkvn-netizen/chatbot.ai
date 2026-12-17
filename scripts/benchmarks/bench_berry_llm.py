"""BenchmarkBerry LLM: đo TTFT/tổng thời gian/tokens/tps cho các cấu hình.

Chạy: python bench_berry_llm.py <nhãn> [num_ctx] [num_predict] [label]
Kết quả ghi vào data/logs/bench_results.csv (append).
"""
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core import config, llm
import ollama

PROMPT = "[binh_thuong] Hãy chào bạn một câu ngắn, 1-2 câu, bằng tiếng Việt."

def bench(num_ctx: int, num_predict: int, label: str) -> dict:
    client = ollama.Client(timeout=config.LLM_TIMEOUT)
    messages = [{"role": "user", "content": PROMPT}]
    options = {
        "num_ctx": num_ctx,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "num_predict": num_predict,
    }
    t0 = time.perf_counter()
    ttft = None
    n_tokens = 0
    first_ts = None
    last_ts = None
    try:
        stream = client.chat(
            model=config.MODEL,
            messages=messages,
            stream=True,
            keep_alive=-1,
            options=options,
        )
        for chunk in stream:
            if first_ts is None:
                first_ts = time.perf_counter()
            content = chunk.get("message", {}).get("content", "")
            n_tokens += max(1, len(content) // 2)
            last_ts = time.perf_counter()
        total = time.perf_counter() - t0
        ttft_s = (first_ts - t0) if first_ts else -1.0
        tps = n_tokens / (last_ts - first_ts) if (last_ts and first_ts and last_ts > first_ts) else -1.0
        result = {
            "label": label,
            "model": config.MODEL,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "ttft_s": round(ttft_s, 2),
            "total_s": round(total, 2),
            "approx_tokens": n_tokens,
            "approx_tps": round(tps, 1),
            "ok": True,
            "error": "",
        }
    except Exception as exc:
        result = {
            "label": label,
            "model": config.MODEL,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "ttft_s": -1.0,
            "total_s": round(time.perf_counter() - t0, 2),
            "approx_tokens": 0,
            "approx_tps": -1.0,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:200],
        }

    row = {"ts": datetime.now().isoformat(timespec="seconds"), **result}
    log_path = os.path.join("data", "logs", "bench_results.csv")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    is_new = not os.path.exists(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        if is_new:
            f.write(json.dumps(list(row.keys()), ensure_ascii=False)[1:-1].replace('"', '') + "\n")
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(str(row[k]) for k in row) + "\n")
    return result


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    pred = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    out = bench(ctx, pred, label)
    print(json.dumps(out, ensure_ascii=False))
