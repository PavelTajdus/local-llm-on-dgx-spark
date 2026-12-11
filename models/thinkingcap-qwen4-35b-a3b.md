# ThinkingCap Qwen 4 35B A3B (NVFP4) on one DGX Spark

A community fine-tune of Qwen 4 35B A3B trained to think shorter
([bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4),
Apache 2.0). Tested in December 2026; it replaced our tuned Qwen 4 FP8 setup
([qwen4-35b-a3b.md](qwen4-35b-a3b.md)) as the fast single-Spark model.

- Checkpoint: NVFP4, revision `0a6ccbe` (46 GB; experts W4A16, the rest BF16, MTP head BF16).
  An FP8 build (`a0c5033`) also exists; with the Qwen 4 FP8 recipe it was exactly as fast as Qwen 4 FP8.
- Engine: the same stock vLLM image as for Qwen 4 (`vllm/vllm-openai@sha256:63a160da…`), no patches.
- Context 262,144 tokens, 8 sequences, GPU memory utilization 0.78.

## Result in short

Same quality as our tuned Qwen 4 FP8 within about ±3 points on the 80-task suite, and about 40 % less time per task.

### Quality: like-for-like A/B with the tuned Qwen 4

Both models on the same machine in one session, each with its own tuned production flags, same image, same 80 tasks,
8 parallel requests, `reasoning_effort` low, three runs per model (seeds differ). Judges GPT-6.1 Sol and GPT-6 Astra,
same reference answers as in [../results/quality.md](../results/quality.md). Per-task scores averaged over the three
runs, paired difference with a 95 % bootstrap interval over tasks.

| | Qwen 4 35B A3B FP8, tuned | ThinkingCap NVFP4 | Δ (95 % CI) |
|---|---:|---:|---:|
| Q (0–100) | 40.7 | 39.3 | −1.4 [−3.5, +0.7] |
| Mechanical checks passed | 84 % | 84 % | 0.0 [−3, +3] |
| Factual correctness (judges, 1–5) | 2.16 | 2.16 | 0.00 [−0.07, +0.08] |
| Usable answers (≥ 4 of 5) | 15 % | 15 % | |
| Files category, tasks fully passed (10 tasks) | 23 % | 23 % | |
| Median time per task | 72 s | 42 s | −41 % |
| 90th percentile time per task | 159 s | 96 s | −40 % |
| Output tokens per task (mean) | 2,261 | 1,651 | −27 % |
| of which thinking | 1,058 | 664 | −37 % |

Q of a single run varied between runs of the same model (Qwen 4: 40.3 / 40.6 / 41.2), so one run per model is not
enough to separate two close models. Our first, single-run comparison against an older untuned Qwen 4 run showed
a 3-point gap with a wide interval [−8, +2] and a "weakness" on file tasks (20 % vs 50 %); both disappeared with
three runs per model under the same conditions.

Leaving out the language check (stray CJK/Cyrillic characters, which we repair in the gateway) changes nothing:
Δ −0.7 [−2.9, +1.5] on the combined score. Both models leak foreign characters at a similar rate.

### Speed (quality gate, thinking low)

| Setup | c1 tok/s (3 prompts) | c8 total tok/s | MTP acceptance |
|---|---:|---:|---:|
| Qwen 4 FP8, tuned recipe | 63–69 | 212 | 77 % |
| ThinkingCap FP8, same recipe | 61–69 | 211–215 | 76–77 % |
| ThinkingCap NVFP4, checkpoint quantization only | 55–64 | 251 | 77 % |
| **ThinkingCap NVFP4, recommended flags** | **70–85** | **284–298** | 76–77 % |

Tool-call checks 8/8 for all variants. Answers without foreign characters: Qwen 4 FP8 29/36, ThinkingCap NVFP4 26/36
(single runs).

Why is it faster? Two things add up: the NVFP4 experts plus online quantization of the BF16 trunk (about +35 % total
throughput at 8 users), and shorter thinking (about 40 % fewer thinking tokens at `low`, 14–26 % fewer at `high`), so
an answer arrives sooner even at the same tok/s.

Interesting side note: going from FP8 to NVFP4 weights did not cost measurable quality on our tasks. With the
earlier NVFP4 conversion of plain Qwen 4 we had seen one garbled Slovak answer in the language gate; with this
checkpoint and three full suite runs we saw no such difference.

## Recommended flags

Full script: [../recipes/thinkingcap-qwen4-35b-a3b-nvfp4.sh](../recipes/thinkingcap-qwen4-35b-a3b-nvfp4.sh).

```
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'
--moe-backend marlin
--quantization-config '{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}'
--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8
--async-scheduling --async-scheduling-depth 3
--disable-flashinfer-autotune
--gpu-memory-utilization 0.78
+ persist /root/.cache and /root/.triton to the host
```

Without the `--quantization-config` the BF16 trunk layers stay unquantized and c8 drops from ~290 to ~250 tok/s.

## Thinking control

Same template knobs as Qwen 4 (`reasoning_effort`: `xhigh`, `high`, `low`, `off`). We run `low` by default.

## Known issues

- Like Qwen 4, it sometimes slips Chinese or Cyrillic characters into Czech/Slovak text (about 1 in 4–5 answers on
  our suite, similar to Qwen 4). We repair these in the gateway.
- Still well behind DeepSeek V4.1 Flash on two Sparks; it is a fast model for simpler tasks.
