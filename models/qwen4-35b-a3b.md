# Qwen 4 35B A3B on one DGX Spark

A fast ~35B MoE model (3B active) for chat and simpler office tasks. Tuned in December 2026.

> Update: we now run the ThinkingCap fine-tune of this model in NVFP4 instead
> ([thinkingcap-qwen4-35b-a3b.md](thinkingcap-qwen4-35b-a3b.md)): same quality on our suite, about 40 % less time
> per task.

- Checkpoint: `Qwen/Qwen4-35B-A3B-FP8` (revision `4d35041`); also tested `RadixArk/Qwen4-35B-A3B-NVFP4` (`7d83fac`).
- Engine: stock vLLM image `vllm/vllm-openai@sha256:63a160da…` (the `qwen4` tag at the time). No third-party patches
  in the final setup.
- Context 262,144 tokens, 8 sequences, GPU memory utilization 0.78.

## Result

Measured with our quality gate (thinking low, model sampling). Speed: decode tok/s per stream (range over the
parallel streams) and total throughput.

| Setup | c1 tok/s | c4 per stream / total | c8 per stream / total | CZ/SK clean | Tools |
|---|---:|---:|---:|---:|---:|
| Stock flags | 32 | 24–25 / 94 | 18–19 / 134 | 26/36 | 8/8 |
| **Recommended (FP8)** | **63** | **40–42 / 158** | **31–33 / 242** | **29/36** | 8/8 |
| NVFP4 variant | 76 | 53–55 / 199 | 40–44 / 309 | 25/36 | 8/8 |

About 2× faster for one user and 1.8× the total throughput at eight users. The language gate did not get worse
(26 → 29 of 36 answers without foreign-script characters: 12 prompts × 3 thinking settings; single runs, so not a
proven improvement), tool
checks stayed 8/8.
The 80-task quality suite was first run on the untuned engine; a later run of the tuned engine (three runs) gave the
same picture (Q 40.7 vs 42.4 for the single untuned run, within run-to-run variation).

After deployment, a smoke check with the quick benchmark (thinking off, see below) showed 62–69 tok/s for one user and
215 tok/s total (28 per stream) at eight users.

Quality score on the 80-task suite: 42/100, about 24 points behind DeepSeek V4.1 Flash and 14–15 behind Gemma 4 31B
and Qwen 3.8 Flash Next. See [../results/quality.md](../results/quality.md).

## Recommended flags

Full script: [../recipes/qwen4-35b-a3b-fp8.sh](../recipes/qwen4-35b-a3b-fp8.sh).

```
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'
--moe-backend triton
--quantization-config '{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"fp8_per_channel","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"fp8_per_channel","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}'
--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8
--async-scheduling --async-scheduling-depth 3
--disable-flashinfer-autotune
--gpu-memory-utilization 0.78
+ persist /root/.cache and /root/.triton to the host
```

## How we tuned

About 50 launch variants, each measured with the quick benchmark ([../bench/bench.py](../bench/bench.py): thinking off,
up to 384 tokens for 3 sequential answers, then up to 256 tokens for 8 parallel answers). Single runs; we did not measure
run-to-run variance, so small differences should not be over-read. The historical client switched thinking off with a top-level `reasoning_effort: "none"`,
and the warm-up batch of 8 was added in the middle of the sweep: one variant re-run after that change went from 152 to
217 tok/s total at 8 users, so c8 numbers before and after are not comparable. The best candidates then went through
the quality gate above. Quick-benchmark numbers below are not directly comparable with the gate table.

## What helped

Observations from our runs, in the order we added them (effects are not strictly additive: MTP also changed the
memory budget):

1. **MTP speculative decoding with 1 draft token.** c1 32 → 44 tok/s. 2 and 3 draft tokens were slower on our
   Czech/Slovak prompts. MTP needed utilization 0.78; at 0.68 the KV cache did not fit a 262k context.
2. **Triton MoE backend.** About +20 % at 8 users, both without MTP and with MTP 1. Marlin was as fast or slightly
   faster, but several Marlin runs had foreign-script characters in the quick check. Some Triton runs did too, so treat
   this as weak evidence; the final Triton setup passed the language gate 29/36, the Marlin round-1 setup 28/36.
3. **Online FP8 per-channel quantization of the BF16 parts of the trunk** (linear attention, shared expert,
   self-attention projections) plus FP8 KV and indexer KV cache: c1 50 → 56, c8 total 175 → 201.
4. **FP8 draft head** (`draft_lm_head_quantization: fp8`): c1 56 → 63.
5. **Async scheduling, depth 3:** no clear effect beyond run-to-run noise; we kept it.
6. **Persistent kernel caches plus a warm-up batch of 8:** removed 4–11 s time-to-first-token spikes after restarts
   (worst first token in the next run: 0.2 s). Observed with this image and these batch shapes.

## What did not help

| Tried | Result |
|---|---|
| FlashInfer autotune | no gain |
| FlashInfer CUTLASS / CUTLASS MoE backends | did not start with the FP8 block-scale checkpoint |
| DeepGEMM MoE | same as default |
| Other linear backends (CUTLASS, Marlin, FlashInfer CUTLASS) | no gain |
| MTP 2–3 draft tokens with the FP8 draft head | slower than MTP 1, time-to-first-token spikes at 8 users |
| NVFP4 KV cache | needs kernel sources missing from the image |
| **DFlash2** (community runtime patch, FP8 and NVFP4) | on our one code prompt 100–127 tok/s, but on our two Czech/Slovak prompts only 42–61 tok/s; the drafter does not seem to predict these languages well |
| **NVFP4 checkpoint** | about 21 % faster for one user and 28 % more total throughput at 8 users, but one Slovak answer contained Arabic-script, CJK and Cyrillic garbage and the language gate dropped to 25/36. We stayed on FP8 |

If your users write mostly English or code, NVFP4 and DFlash2 are worth trying; for Czech/Slovak they were not.

## Updated MTP weights (revision 96ea0a8)

A later upload of the checkpoint with updated MTP weights was slower for us: with MTP 1, draft acceptance fell from
77 % to 69 % on our Czech/Slovak prompts and total throughput at 8 users from 212 to 200–205 tok/s; MTP 2 and 3
were slower still at 8 users. Language and tool checks did not change beyond noise. We stayed on `4d35041`.

## Thinking control

The chat template reads `chat_template_kwargs.reasoning_effort` with values `xhigh`, `high`, `low`, `off`; the
template default is `high`. For everyday use we found `low` a good default, with `high` for hard tasks. Sampling from the model's
`generation_config`: temperature 1.0, top_p 0.95, top_k 20.

## Known issues

- Rarely, an invented Czech word in a long answer.
- Weaker than larger models on files, web and instruction-heavy tasks (see the quality table).

## Credits

The MTP + FP8 draft head + online FP8 trunk quantization ideas came from community DGX Spark recipes for this model:
[prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark](https://github.com/prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark)
(also the source of the DFlash2 patch we tested) and a recipe by GitHub user LowKey88.
