# Quality: 80-task Czech/Slovak office suite

Method: [../methodology.md](../methodology.md). The suite is provisional (not frozen); treat these as one careful
measurement, not a leaderboard.

- Q is 0–100. Each candidate answer is compared pairwise with a reference answer (written by Claude Opus 5.5) by
  two judges (GPT-6.1 Sol, GPT-6 Astra), in both orders.
- Differences between local models are paired differences with 95% bootstrap intervals (tasks and judges resampled
  together). A difference counts as resolved only if it is at least 5 points **and** a paired permutation test is
  significant (p < 0.05, Holm-corrected across all pairs).
- This is a ranking of local models only; see [About the reference](#about-the-reference).

## Main table (same comparison run, six local models)

| Model | Hardware | Q | Δ vs DeepSeek (95% CI) | Usable answers |
|---|---|---:|---:|---:|
| DeepSeek V4.1 Flash, EXL3 2.75 bpw | 2× Spark | 66.7 | – | 66 % |
| Gemma 4 31B IT, NVFP4 | 1× Spark | 57.5 | −9.2 [−14.4, −4.3] | 50 % |
| Qwen 3.8 Flash Next, NVFP4 | 1× Spark | 56.8 | −10.0 [−14.4, −5.6] | 56 % |
| Qwen 4 35B A3B, FP8 (untuned engine) | 1× Spark | 42.4 | −24.3 [−29.4, −19.3] | 18 % |
| Inkling 2 Mini, NVFP4/MXFP8 | 1× Spark | 41.9 | −24.9 [−29.9, −19.8] | 18 % |
| Qwen 3.6 35B A3B, NVFP4 | 1× Spark | 37.8 | −29.0 [−34.9, −22.9] | 15 % |

"Usable" = the judges' mean usability rating for the answer is at least 4 of 5.

Other pairs: Gemma 4 31B vs Qwen 3.8 Flash Next +0.8 [−4.0, +5.2] (not resolved); Qwen 3.8 Flash Next vs Qwen 4
+14.3 [+9.6, +19.3]; Gemma 4 31B vs Qwen 4 +15.1 [+10.3, +20.0]; Qwen 4 vs Inkling 2 Mini +0.6 [−3.4, +4.7] and
Qwen 4 vs Qwen 3.6 +4.7 [−0.2, +9.3] (both not resolved).

## About the reference

The reference answers were written by Claude Opus 5.5. They are only the common yardstick for the pairwise
comparison; the reference model itself is not scored and is not part of any table.

## More models (earlier comparison run, same two judges)

| Model | Hardware | Q |
|---|---|---:|
| Qwen 3.8 27B, NVFP4 (SGLang) | 1× Spark | 51.6 |
| Gemma 4 26B A4B, NVFP4 | 1× Spark | 49.8 |
| Ornith 1.5 35B A3B, NVFP4 | 1× Spark | 36.8 |
| Laguna S 2.1, NVFP4 | 1× Spark | 32.5 |
| Granite 4.2 30B, NVFP4 | 1× Spark | 29.6 |
| Ling 3.0 Flash, int4 (SGLang) | 1× Spark | 21.5 |
| Granite 4.2 8B, NVFP4 | 1× Spark | 16.1 |
| K2 Horizon 32B, NVFP4 | 1× Spark | 5.2 |

These come from an earlier comparison run with the same judges and reference answers; DeepSeek, Gemma 4 31B, Qwen 3.8 Flash Next, Inkling 2
Mini and Qwen 3.6, which were in both runs, scored within one point of their main-table Q there (Qwen 4 was not in it). K2 Horizon's score includes 5 multi-turn tasks it could not run (its chat template
requires a thinking field in the history), 4 tool-history failures and 4 timeouts, all counted as failures. It is a
score of the whole setup, not only of the model.

## Per category (main panel, Q)

| Model | Writing | Contracts | Long ctx | RAG | Instr. | Files | Data | Web |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 69 | 68 | 61 | 58 | 93 | 58 | 69 | 52 |
| Gemma 4 31B IT | 60 | 48 | 55 | 60 | 90 | 35 | 68 | 41 |
| Qwen 3.8 Flash Next | 62 | 45 | 51 | 58 | 83 | 47 | 56 | 50 |
| Qwen 4 35B A3B | 45 | 39 | 38 | 42 | 65 | 30 | 47 | 29 |
| Inkling 2 Mini | 44 | 35 | 38 | 41 | 80 | 27 | 53 | 4 |
| Qwen 3.6 35B A3B | 38 | 28 | 34 | 42 | 73 | 43 | 15 | 20 |

Categories have 6–14 tasks each; per-category numbers are descriptive only.

## A third judge, and why it is not in the main table

We also ran a Claude judge as a third panel member. Because of budget it was not the same Claude model for all
candidates (Claude Fable 5.1 for Gemma 4 31B, Qwen 3.8 Flash Next and Qwen 3.6; Claude Opus 5.5 for DeepSeek,
Qwen 4 and Inkling), so we keep it out of the main comparison. The ranking of the
candidates was the same with and without the third judge, except that Gemma 4 31B and Qwen 3.8 Flash Next swapped
places (within noise).

## How each model was run

Common to all: the suite's own task system prompt and a text-based tool protocol (no native tool parser), output cap
16,384 tokens with one retry at 32,000 where the endpoint allowed it, tasks unchanged.

| Model | Engine and settings | Thinking | Parallel requests |
|---|---|---|---:|
| DeepSeek V4.1 Flash | vLLM fork for DGX Spark, TP2, DSpark speculative decoding, FP8 KV, 131k context; shared server, request priority 1 | thinking on, `reasoning_effort` low | 4 |
| Qwen 3.8 Flash Next | vLLM, 64k context, no MTP; with a 3,000-token thinking cap and a one-line "think briefly" system note added to requests; no 32k retry | low | 8 |
| Qwen 3.6 35B A3B | vLLM, 131k context; no 32k retry | off | 8 |
| Gemma 4 31B IT | vLLM, NVFP4 (ModelOpt), 262k context, defaults | model default | 8 |
| Gemma 4 26B A4B | vLLM, NVFP4, 262k context | on | 8 |
| Qwen 4 35B A3B | vLLM, untuned (no MTP, default KV), 262k context | `reasoning_effort` low | 8 |
| Inkling 2 Mini | vLLM nightly, 262k context, no speculative decoding | `reasoning_effort` low | 8 |
| Qwen 3.8 27B | SGLang, NVFP4 | low | 8 |
| Ling 3.0 Flash | SGLang, int4 | model default | 8 |
| Ornith 1.5, Granite 4.2 30B/8B, Laguna S 2.1 | vLLM, NVFP4 | model default or low; Laguna with thinking on | 8 |
| K2 Horizon 32B | vLLM, 64k context | model default; multi-turn tasks failed (see above) | 8 |

The Qwen 4 score in the main table was measured on the untuned engine. The tuned engine was measured later in the
A/B below (Q 40.7 over three runs, versus 42.4 for the single untuned run).

## Like-for-like A/B: ThinkingCap NVFP4 vs tuned Qwen 4 FP8 (December 2026)

Both on one Spark in one session, each with its tuned production flags, same vLLM image and settings as above
(`reasoning_effort` low, 8 parallel requests), three full runs per model with different seeds, same judges and
reference. Per-task scores averaged over the runs; paired difference with a 95 % bootstrap over tasks.

| Model | Q | Δ vs Qwen 4 (95% CI) | Median time per task |
|---|---:|---:|---:|
| Qwen 4 35B A3B FP8, tuned | 40.7 | – | 72 s |
| ThinkingCap Qwen 4 35B A3B NVFP4, tuned | 39.3 | −1.4 [−3.5, +0.7] | 42 s |

Single-run Q of the same model varied by about 1 point (Qwen 4: 40.3 / 40.6 / 41.2), and per-category numbers
from one run varied much more (files category: 16 / 31 / 31). One run per model is not enough to compare two close
models; see [../models/thinkingcap-qwen4-35b-a3b.md](../models/thinkingcap-qwen4-35b-a3b.md) for details.
