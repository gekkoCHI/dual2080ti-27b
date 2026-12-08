"""Prompt-processing (prefill) and generation (decode) speed vs. context length, via LM Studio's
OpenAI-compatible API. Streams each request so time-to-first-token and decode time are separated.

    python scripts/bench_lmstudio.py --base-url http://localhost:1234 --model qwen3.8-27b

Writes data/bench_<timestamp>.csv: one row per (context length, repeat).
  prefill_tok_s = prompt_tokens / time_to_first_token
  decode_tok_s  = (completion_tokens - 1) / (time of last token - time of first token)
Reasoning is turned off for the benchmark (reasoning_effort "none") so the output length is controlled.
Run it with nothing else using the GPUs.
"""
import argparse
import csv
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

FILLER = ("The committee reviewed incoming data on output, employment, and prices, and discussed the "
          "outlook for financial conditions and the risks around it. ")   # ~25 tokens


def one(base, model, n_ctx_words, gen_tokens):
    prompt = FILLER * max(1, n_ctx_words // 25) + "\nSummarise the text above in a long paragraph."
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
            "max_tokens": gen_tokens, "temperature": 0, "reasoning_effort": "none",
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                now = time.perf_counter()
                t_first = t_first or now
                t_last = now
    pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
    ttft = (t_first - t0) if t_first else None
    dec = (t_last - t_first) if t_first and t_last and t_last > t_first else None
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft, 3) if ttft else None,
            "prefill_tok_s": round(pt / ttft, 1) if pt and ttft else None,
            "decode_tok_s": round((ct - 1) / dec, 2) if ct and dec else None,
            "total_s": round(time.perf_counter() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:1234")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--contexts", nargs="*", type=int, default=[500, 2000, 8000, 16000, 32000, 60000],
                    help="approximate prompt lengths in tokens (must fit the loaded context)")
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    out = Path(__file__).resolve().parents[1] / f"data/bench_{datetime.now():%Y%m%d_%H%M}.csv"
    one(a.base_url, a.model, 200, 32)   # warm-up, not recorded
    rows = []
    for n in a.contexts:
        for k in range(a.repeats):
            r = {"context_target": n, "repeat": k, **one(a.base_url, a.model, n, a.gen)}
            rows.append(r)
            print(r, flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
