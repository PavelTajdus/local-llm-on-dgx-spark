# DeepSeek V4.1 Flash on two DGX Sparks

Our quality model: hard questions, long documents and coding agents.

- Checkpoint: community EXL3 2.75 bpw quantization of `deepseek-ai/DeepSeek-V4.1-Flash-1017`
  ([HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark),
  revision `f53132c`) plus two Engram shards from the original checkpoint (revision `1bae0e1`). About 400 GB on disk per node.
- Engine: community vLLM fork for DGX Spark, image `ghcr.io/henryous/deepseek-v41-1017-dgx-spark` tag v32
  ([HeNryous/deepseek-v41-1017-dgx-spark](https://github.com/HeNryous/deepseek-v41-1017-dgx-spark)), following the recipe
  [sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41) (commit `cc59c36`).
- Two Sparks, tensor parallel 2 over two direct 200 Gb/s RoCE links (see [../hardware.md](../hardware.md)).

## Quality

On our 80-task Czech/Slovak office suite DeepSeek V4.1 Flash was the best local model: Q 66.7, ahead of
Gemma 4 31B by 9.2 points (95% CI 4.3 to 14.4) and Qwen 3.8 Flash Next by 10.0 (5.6 to 14.4), and about 24–29 points
ahead of the 3B-active MoE models. Its weakest categories were web search (52) and files and RAG (58) (descriptive; 6–14 tasks per
category).
Table: [../results/quality.md](../results/quality.md).

Language: a single Chinese word sometimes replaces a Czech/Slovak word in long texts. Our measurements:

| Sample | Texts with CJK |
|---|---:|
| Our 2.75 bpw build, temperature 1.0, top_p 0.95, 80 long CZ/SK texts | 3/80 |
| Same, other sampling variants (top_p 0.90, top_k 20, temperature 0.8) | 2–5/80 |
| Official DeepSeek API, same 80 prompts | 5/80 |
| Hosted FP8 endpoint, same 80 prompts | 1/80 |

The leakage also happens on hosted builds, so it is at least partly a model trait; these samples are too small to
measure any extra effect of our quantization. Sampling changes did not remove it and did not change quality measurably.

On a separate amount-extraction test (136 Czech/Slovak tasks, strict match) DeepSeek scored 71.3–74.3 % across the
sampling variants.

## Recommended profile

| Setting | Value |
|---|---|
| Context | 131,072 tokens |
| Max sequences | 12 (the KV pool holds about 10 full-length contexts) |
| Batched tokens per step / long-prefill threshold | 2,048 / 170 |
| KV cache | FP8 (`fp8_ds_mla`), 3.5 GiB per rank |
| GPU memory utilization | 0.86 |
| Speculative decoding | DSpark, adaptive: 5 draft tokens for 1–4 running requests, 3 for 5–8, 2 for 9–10, 1 for 11–12 |
| CUDA graphs | `FULL_DECODE_ONLY`, explicit capture sizes up to 32 |
| Engram | CPU + disk offload |
| Scheduler | `--scheduling-policy priority` |
| Images (vision) | off (saves memory) |

Launch outline: [../recipes/deepseek-v4.1-flash-tp2.md](../recipes/deepseek-v4.1-flash-tp2.md).
Startup (worker first, then head) to a healthy API: about 6–6.5 minutes.

## Speed

Short Czech/Slovak/code prompts, 512 forced output tokens, thinking off, temperature 1.0, top_p 1.0, top_k 20,
per-stream median tok/s:

| Concurrent requests | 1 | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| tok/s per stream | 55.6 | 28.1 | 19.0 | 14.7 |

## Long context

Single request, measured once per point. Cold = nothing cached; warm = a slightly different prompt with the same
prefix. Prefill = cold prompt tokens / time to first token (includes any waiting). Decode is from the cold request.

| Cold / warm prompt tokens | First token cold | First token warm | Prefill | Decode |
|---|---:|---:|---:|---:|
| 11,641 / 15,785 | 5.6 s | 2.4 s | ~2,080 tok/s | 67 tok/s |
| 30,176 / 31,832 | 14.2 s | 1.2 s | ~2,130 tok/s | 69 tok/s |
| 60,550 / 64,153 | 29.0 s | 2.2 s | ~2,090 tok/s | 71 tok/s |
| 102,810 / 99,836 | 49.9 s | 0.9 s | ~2,060 tok/s | 68 tok/s |

The warm requests still had 380–4,265 uncached tokens; we did not measure how much of the warm first-token time
that accounts for.
A cold 100k-token document means about 50 seconds of waiting; prefix caching makes follow-up questions fast, so keep the
beginning of a conversation stable.

A larger step (4,096 batched tokens, threshold 340) reached ~2,330 tok/s prefill on the 32–100k points (1,390 tok/s on
the first 16k point) and helped agents slightly, but that configuration also ended up with a smaller KV pool, so the
comparison is not clean. We kept 2,048.

## Mixed load: chat users and coding agents

6 chat users (short prompts, 500-token answers, 4–12 s pause) plus N coding agents (55–130k token contexts, no pause).
Requests admitted for 420 s; requests in flight were allowed to finish. Agents had priority 1, chat priority 0
(lower is served first).

| Agents | Chat first token median / p90 / max | Chat decode median / p10 | Agent decode median | Agent steps |
|---:|---:|---:|---:|---:|
| 0 (240 s run) | 0.3 / 0.4 / 0.4 s | 26.0 / 24.1 tok/s | – | – |
| 1 | 0.4 / 1.7 / 25.1 s | 17.4 / 15.5 tok/s | 34.1 tok/s | 37 |
| 2 | 0.5 / 14.2 / 26.2 s | 14.0 / 10.0 tok/s | 25.3 tok/s | 54 |
| 3 | 0.6 / 21.2 / 26.6 s | 12.8 / 5.6 tok/s | 19.5 tok/s | 60 |

What we learned:
- Our chat target was at least 15 tok/s per stream and a fast first token. With six chats and one agent the
  10th percentile was 15.5 tok/s, but 6 of 61 chat answers were below 15 (slowest 9.3 tok/s) and the worst first token
  took 25 s, so even that run did not fully meet the target. One agent request in that run was rejected for exceeding
  the 131,072-token context. With two or more agents the target was clearly missed.
- The long first-token waits coincide with **cold starts of agents**: cold agent first tokens took 26–28 s with one agent
  (55k-token context), 27–55 s with two and 27–93 s with three (including any waiting). That is the likely cause; our logs do not separate queueing from prefill. Once an agent is warm, its prefix
  cache hit rate was 94–98 % and each step added only ~1,800 new tokens.
- **Priority 5 or higher** turns on this fork's background throttling: chats were fully protected, but agents starved
  (no completed steps within 7 minutes). Periodic forced prefill (every 24 or 64 steps) did not fix that.
- **Priority 1 for agents** was the best compromise we found: chat jumps the queue, agents keep working.
- Without any priority, three agents pushed chat first-token time to about 90 s at their cold start.
- Our load model has no pauses for agent tool execution and short reading pauses for chat users. We expect real use
  to be lighter, but we have not measured that.

## Things to know

- Use the fork's `fp8` KV type, which maps to `fp8_ds_mla`; do not use `fp8_e4m3` from other recipes.
- Pre-build the fork's JIT extensions before the first serve (with weights loaded, JIT compilation can run out of memory).
- No inference during large file copies or hashing (see the page-cache note in [../hardware.md](../hardware.md)).
- Restart both ranks together; restarting only the worker leaves the head unusable.
- `min_p` and `logit_bias` are rejected together with speculative decoding.
- For streamed tool calls we use a small local change to the fork's tool parser (incremental tool arguments). The
  stock v32 image works, but streamed tool-argument chunks behave differently.

## Also tried on two Sparks

Same short-prompt protocol as above (top_k 20 where required):
- **DeepSeek V4.1 Flash on TensorFold** (EAQ 2.9 bpw): 64.5 tok/s for one user, 21.9 per stream at 8, but worse
  first-token times under load (c8 p90 1.1 s vs 0.6 s); its c16 number (16.7, higher than c12) looked anomalous.
  Not adopted yet.
- **GLM 5.3 Flash FP4**: 26.9 tok/s for one user, 9.9 per stream at 8 with a 50 s p90 first token; 50 % strict on the
  amount-extraction test (DeepSeek 73.5 % in the same comparison). Not adopted.
