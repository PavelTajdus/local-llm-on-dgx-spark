# Local LLMs on NVIDIA DGX Spark: tests and tuning notes

Can a desk-sized box run an LLM good enough for everyday office work, with no data leaving the building? That is
the question behind these notes. From September to December 2026 we tested open-weight LLMs on one and two NVIDIA
DGX Spark machines on office-type tasks (chat, writing and checking documents, spreadsheets, coding agents), mostly
in Czech and Slovak.

Along the way we tested more than fifteen models, tuned the most promising ones and measured them with our own speed
benchmarks and an 80-task quality suite. This repository collects what we learned:

- **which models are worth running** on one Spark and on two linked Sparks, and how they compare with each other;
- **how fast they really are** with several users at once, with long documents and with agents running alongside chat;
- **which launch settings made the difference** (for one model, tuning doubled the speed for a single user);
- **what went wrong**: memory pitfalls of the unified-memory design, models that slip Chinese or Cyrillic characters
  into Czech text, settings that looked faster but broke something.

Smaller languages are a weak spot of many open models, so if you serve users in a language other than English, the
language-hygiene results may save you some time.

We are not affiliated with NVIDIA or any model vendor. Numbers come from our setup and our workloads; treat them as
data points, not guarantees. Corrections and your own measurements are welcome as issues.

## Hardware in short

| Setup | What we tested there |
|---|---|
| 1× DGX Spark (GB10, 128 GB unified memory) | ~35B MoE models (3–4B active) and dense models around 30B |
| 2× DGX Spark, linked directly with 200 Gb/s RoCE, tensor parallel 2 | large MoE models (DeepSeek V4.1 Flash, GLM 5.3 Flash) |

Details, memory budgets and gotchas: [hardware.md](hardware.md).

## What we test

- **Speed:** decode tok/s for 1, 4 and 8 concurrent users, time to first token, long-context prefill, mixed chat + agent load.
- **Quality:** a hand-written suite of 80 office tasks in Czech and Slovak (writing, contracts, long documents, RAG,
  instruction following, files, data, web search), graded pairwise by LLM judges against
  reference answers.
- **Language hygiene:** many open models leak Chinese/Cyrillic characters or words into Czech/Slovak output. We count it.
- **Tool calling** through the OpenAI-compatible API.

Method: [methodology.md](methodology.md).

## Quality at a glance

Q (0–100) on the 80-task suite. Two judges (GPT-6.1 Sol, GPT-6 Astra) compared each model's answer with a reference
answer written by Claude Opus 5.5, all models in one comparison run.

| Model | Hardware | Q | Δ vs DeepSeek (paired, 95% CI) |
|---|---|---:|---:|
| DeepSeek V4.1 Flash (EXL3 2.75 bpw) | 2× Spark | **66.7** | – |
| Gemma 4 31B IT (NVFP4) | 1× Spark | 57.5 | −9.2 [−14.4, −4.3] |
| Qwen 3.8 Flash Next (NVFP4) | 1× Spark | 56.8 | −10.0 [−14.4, −5.6] |
| Qwen 4 35B A3B (FP8) | 1× Spark | 42.4 | −24.3 [−29.4, −19.3] |
| Inkling 2 Mini (NVFP4/MXFP8) | 1× Spark | 41.9 | −24.9 [−29.9, −19.8] |
| Qwen 3.6 35B A3B (NVFP4) | 1× Spark | 37.8 | −29.0 [−34.9, −22.9] |

Three tiers: DeepSeek; Gemma 4 31B and Qwen 3.8 Flash Next (not distinguishable from each other); Qwen 4, Inkling 2 Mini
and Qwen 3.6 (not distinguishable from each other).

This is a ranking of local models only. The reference answers serve as a common yardstick; the reference model
itself is not scored (see [results/quality.md](results/quality.md#about-the-reference)).

Eight more models and per-category results: [results/quality.md](results/quality.md). Speed:
[results/speed.md](results/speed.md) (different protocols per section, so compare within a table only).

Short version:
- **DeepSeek V4.1 Flash on two Sparks was clearly the best local model** on our Czech/Slovak office tasks, about
  9–10 points ahead of the best single-Spark models (both differences resolved).
- **On one Spark, Gemma 4 31B and Qwen 3.8 Flash Next led; Qwen 4 35B A3B, Inkling 2 Mini and Qwen 3.6 were
  roughly 14–20 points further behind.** Qwen 4 35B A3B is still a good fast model for simple tasks: it is quick and handled our
  tool-call checks reliably.
- **A fine-tune with shorter thinking made it faster at the same quality.** ThinkingCap Qwen 4 35B A3B in NVFP4
  matched the tuned Qwen 4 FP8 within about ±3 points over three full suite runs each (Q 39.3 vs 40.7, difference not
  significant) and needed about 40 % less time per task. Going from FP8 to NVFP4 weights did not cost measurable
  quality here.
- **Run the suite more than once.** A single run per model suggested a 3-point gap and a weakness on file tasks;
  three runs under identical conditions showed neither.
- **Tuning matters a lot.** In our quality gate (thinking low) Qwen 4 35B A3B went from 32 to 63 tok/s for one user and
  from 134 to 242 tok/s total at eight users, using only stock vLLM options, without hurting our language and tool checks.

## Models

- [ThinkingCap Qwen 4 35B A3B NVFP4](models/thinkingcap-qwen4-35b-a3b.md): 1 Spark, fine-tune with shorter thinking;
  same quality as tuned Qwen 4 in a three-run A/B, about 40 % less time per task. Our current fast model.
- [Qwen 4 35B A3B](models/qwen4-35b-a3b.md): 1 Spark, full speed tuning (MTP, FP8 draft head, MoE backends, NVFP4, DFlash2).
- [DeepSeek V4.1 Flash](models/deepseek-v4.1-flash.md): 2 Sparks, tensor parallel, long context, mixed chat and agent load.

More model pages (Qwen 3.6, Qwen 3.8 Flash Next, Gemma 4, Inkling 2 Mini, GLM 5.3 Flash, Nemotron 3.5) will follow.

## Repository layout

```
hardware.md            setups, memory budgets, gotchas
methodology.md         how we measure speed and quality
models/                one page per model: what we tried, what helped, recommended settings
recipes/               launch scripts (ThinkingCap NVFP4, Qwen 4 FP8) and launch outline (DeepSeek, two nodes)
bench/                 small stdlib-only benchmark script
results/               summary tables
```

## Credits

Several of our best settings came from recipes published by the DGX Spark community; links are on the model pages.

## License

MIT, see [LICENSE](LICENSE).
