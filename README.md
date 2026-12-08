# dual2080ti-27b

A home AI station that runs a **27-billion-parameter reasoning model on two consumer GPUs from 2018**
(2x NVIDIA RTX 2080 Ti, 11 GB each). It has served a research workload for days at a time: about
**4,800 long reasoning calls and 9.6 million generated tokens** for an economics simulation
([VirtualFed](https://github.com/gekkoCHI/virtualfed)).

**Result: about 35 tokens/second of generation, single stream, steady from short answers to 20k-token reasoning traces.**

![throughput](figures/throughput_hist.png)

## Setup

| Part | What |
|---|---|
| GPUs | 2x NVIDIA GeForce RTX 2080 Ti (Turing, 11 GB GDDR6 each, 22 GB total) |
| CPU | Intel Core i9-10850K (10 cores / 20 threads) |
| Motherboard | ASUS ROG Maximus XII (Z490) |
| RAM | 32 GB DDR4 (2x 16 GB) |
| OS / driver | _to be added_ |
| Server | [LM Studio](https://lmstudio.ai) 0.4.29, OpenAI-compatible API on the local network |
| Model | Qwen3.8-27B (dense), GGUF **Q4_K_M** quantization by unsloth (`Qwen3.8-27B-UD-Q4_K_M.gguf`) |
| Context loaded | 65,536 tokens (model maximum 262,144) |
| Client | A separate PC sends requests over the LAN, one at a time |

## Performance (measured on the real workload)

> **Workload: VirtualFed.** All timings below come from the [VirtualFed](https://github.com/gekkoCHI/virtualfed)
> project (simulated FOMC votes); other projects on this station will get their own tables.

From 4,800 chat-completion calls logged in two VirtualFed research runs (Dec 2026): thinking mode on,
temperature 0.6, top-p 0.95, top-k 20, outputs of about 300 to 20,000 tokens.
`secs` is the full wall-clock time of each request (prompt processing included), so these are
**end-to-end** generation speeds; pure decode is slightly faster.

| Metric | Value |
|---|---|
| Calls measured | 4,800 |
| Tokens generated | 9.64 M |
| Wall-clock GPU time | 76.1 h |
| Throughput, median per call | **34.8 tok/s** |
| Throughput, 5th-95th percentile | 32.0 - 36.7 tok/s |
| Throughput, aggregate (all tokens / all time) | 35.2 tok/s |
| Output length, median (max) | 1,432 (20,090) tokens |
| Calls cut at the 32,768-token cap | 0 |

| Output length | Calls | Median tok/s | Median seconds |
|---|---|---|---|
| <1k | 1,692 | 33.7 | 19 |
| 1k-2k | 1,380 | 34.9 | 41 |
| 2k-4k | 1,179 | 35.4 | 79 |
| 4k-8k | 485 | 35.5 | 141 |
| 8k+ | 64 | 35.9 | 272 |

Speed does not drop as the reasoning trace grows: time per call is a straight line in output length.

![time vs tokens](figures/time_vs_tokens.png)

### Things learned

- **One request at a time is as fast as two.** Sending two requests in parallel gave no extra
  throughput, so the research runner sends calls sequentially.
- **Reproducible output.** With a fixed seed and one request at a time, rerunning the same prompt gave
  byte-identical reasoning and answers. In a test with two concurrent requests, outputs diverged (most likely from request batching).
- **Long, unattended runs.** Multi-day runs with checkpointing after every call; a stopped run
  resumes from the last finished call.

### Coming next

`scripts/bench_lmstudio.py` measures **prompt-processing (prefill) speed and decode speed separately
at context lengths from 0.5k to 60k tokens**. It will be run when the station is free and the results
added here.

## Reproduce

```
pip install pandas matplotlib numpy
python scripts/analyze_timing.py                   # tables + figures from data/virtualfed_calls_timing.csv
python scripts/bench_lmstudio.py --base-url http://<station-ip>:1234 --model qwen3.8-27b
```

`data/virtualfed_calls_timing.csv` (VirtualFed workload) has one row per call: run, finish time, completion tokens, seconds,
tokens/second, finish reason. It contains timings only, no prompts or outputs.
