# Speed

Decode tok/s per stream is a client-side estimate: completion tokens minus one, over the time from the first to the
last streamed chunk. The sections use different protocols; compare numbers within one table only.

## Protocol 1: model comparison (October 2026)

Four short prompts (Czech, Slovak, English code), 512 forced output tokens, two rounds per worker, thinking off.
Per-stream median tok/s at 1, 4, 8, 12 and 16 concurrent requests.

| Model / engine | Hardware | c1 | c4 | c8 | c12 | c16 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash, vLLM fork, EXL3 2.75 bpw (T 1.0, top_p 1.0, top_k 20) | 2× Spark | 55.6 | 28.1 | 19.0 | 14.7 | – |
| DeepSeek V4.1 Flash, TensorFold, EAQ 2.9 bpw | 2× Spark | 64.5 | 32.3 | 21.9 | 14.9 | 16.7 (anomalous) |
| GLM 5.3 Flash, FP4, vLLM | 2× Spark | 26.9 | 13.1 | 9.9 | – | – |
| Qwen 3.6 35B A3B, NVFP4, vLLM, 8 slots | 1× Spark | 78.4 | 49.1 | 36.5 | 36.4 (queued) | 36.3 (queued) |
| Nemotron 3.5 Bolt, TensorFold | 1× Spark | 43.9 | 29.0 | 22.4 | 17.6 | 14.1 |

Notes:
- GLM 5.3 Flash at c8 had a 50 s p90 time to first token; not usable for interactive work in our setup.
- TensorFold was faster per stream for DeepSeek, but its time to first token under load was worse
  (c8 p90 1.1 s vs 0.6 s), and it uses a fixed default seed (quality tests need explicit random seeds).
- Long Czech/Slovak texts with foreign-script characters, same comparison: DeepSeek 1–2/40 (top_p 0.95),
  Qwen 3.6 1/40, GLM 5.3 Flash 3/40, Nemotron 3.5 Bolt 33/40.

## Protocol 2: Qwen 4 35B A3B quality gate (December 2026)

Thinking low, model sampling. Per-stream range and total throughput. Details and the quick-benchmark tuning runs:
[../models/qwen4-35b-a3b.md](../models/qwen4-35b-a3b.md).

| Setup | c1 | c4 per stream / total | c8 per stream / total |
|---|---:|---:|---:|
| Qwen 4 35B A3B FP8, stock vLLM flags | 32 | 24–25 / 94 | 18–19 / 134 |
| Qwen 4 35B A3B FP8, tuned | 63 | 40–42 / 158 | 31–33 / 242 |
| Qwen 4 35B A3B NVFP4, tuned (not used, see model page) | 76 | 53–55 / 199 | 40–44 / 309 |

## Two-Spark model under long context and mixed load

See [../models/deepseek-v4.1-flash.md](../models/deepseek-v4.1-flash.md#long-context).
