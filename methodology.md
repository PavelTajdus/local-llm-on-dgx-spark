# Methodology

General rules for every test:
- **Clean model settings.** The speed benchmarks and the language gate use no system prompt of ours and no
  thinking-token budgets, only the model's own thinking switch. Sampling is stated per test. The simulated coding agent
  in the mixed-load test has its own short coding system prompt. The quality suite adds its own task system prompt and tool protocol, the same for every model.
  Exceptions are listed in [results/quality.md](results/quality.md#how-each-model-was-run).
- **Pinned versions.** Container image and model revision are recorded for every result.
- **Speed and quality are measured separately.** Speed never enters the quality score.

## Speed

### Quick tuning benchmark ([bench/bench.py](bench/bench.py))

Used to compare many launch variants of the same model quickly (1–2 minutes per variant).

- Thinking off (model-specific switch, see the script), streamed, temperature 0.7.
- 2 short warm-up requests, then **c1**: 3 sequential answers with `max_tokens` 384 (Czech text, Python code, Slovak e-mail).
- Warm-up batch of 8 parallel requests (catches kernel JIT for batched shapes), then **c8**: 8 parallel answers with `max_tokens` 256.
- Reported: per-answer decode tok/s (client-side estimate: completion tokens minus one, over the time from the first to
  the last streamed chunk), c8 total throughput, c8 time to first token, a simple count of CJK/Hangul/Cyrillic characters
  (not a language check), request errors, and one tool-call check.

The prompts in this repository are neutral equivalents of the ones we used (same languages, task types and lengths),
not the exact originals.

### Quality gate for speed variants

After a variant wins on speed, we re-check that it did not damage output:
- 12 Czech/Slovak prompts (e-mails, summaries, translations, explanations), each at thinking off, low and high
  (36 answers), model sampling. An answer passes when it contains no foreign-script characters and is in the right language.
- 4 tool-calling cases (including one where no tool should be called), each at two thinking settings (8 checks).
- c1, c4 and c8 speed with thinking low.

### Long context and mixed load (two-Spark model)

- Cold and warm prompts at 16k, 32k, 64k and 100k tokens: time to first token, prefill tok/s, decode tok/s.
- **Mixed load:** 6 simulated chat users (short Czech/Slovak prompts, 500-token answers, 4–12 s pause) plus 0–3
  simulated coding agents (55–130k token context; each step generates 300 tokens and adds ~1,500 tokens of simulated
  tool output; no pause).
  Requests admitted for 420 s (240 s for chat only); requests in flight finish afterwards. Target for chat: at least
  15 tok/s per stream and a first token within a few seconds.

## Quality: 80-task office suite

- **80 hand-written tasks**, 48 in Czech and 32 in Slovak, plus 8 development tasks that are not scored.
- Categories:

| Code | Category | Tasks | What it tests |
|---|---|---:|---|
| W | Writing | 14 | e-mails, letters, minutes, announcements; several constraints at once, tone, facts from a source |
| C | Contracts | 12 | critical reading of contracts and terms: risks, penalty and deadline calculations, what the contract does not cover |
| L | Long context | 10 | 6–14 thousand words of documents; scattered facts, similar deadlines in different documents |
| R | RAG | 10 | passages with conflicting or outdated facts, citations, abstaining when the answer is missing |
| I | Instructions / chat | 10 | many formal constraints, multi-turn chat with a correction in turn 2 |
| F | Files | 10 | create DOCX/XLSX/PDF through tools; formulas, structure, content from a source |
| D | Data | 8 | tables in the prompt, calculations, aggregation, conclusions, broken data |
| S | Web | 6 | `web_search` / `fetch_url` over fixed results: outdated vs. current, authority, prompt injection |

- **Automatic checks (P, M):** numbers in the right role and unit, dates, formats, real files reopened and verified
  (spreadsheet formulas recomputed with perturbed inputs), structure.
- **Reference answers:** written by Claude Opus 5.5. They are only the common yardstick for the pairwise comparison;
  the reference model is not scored.
- **Judges:** GPT-6.1 Sol and GPT-6 Astra grade each candidate answer pairwise against the reference answer, unlabeled
  and in both orders, seeing all turns and final files but no reasoning. The two judges agree closely (Spearman 0.97).
  A third, Claude-based judge was not the same model for all candidates, so it is not in the main tables
  (see [results/quality.md](results/quality.md#a-third-judge-and-why-it-is-not-in-the-main-table)).
- **Score:** Q = 100 × (mean − 1) / 4 on the judges' 1–5 scale; a judgment with a judge-flagged critical error is
  capped at 40. Automatic critical failures cap a separate "gated" score, not shown here.
- **Statistics:** 95% intervals from a paired bootstrap with 10,000 iterations, resampling tasks and judges together.
  A difference between two local models counts as resolved only if it is at least 5 points and a paired permutation
  test is significant (p < 0.05 after Holm correction across all pairs).
- **Run settings:** low or default thinking, output cap 16,384 tokens with one retry at 32,000 where the endpoint
  allowed it; parallel requests 3–8. Per-model details in [results/quality.md](results/quality.md#how-each-model-was-run).
- The suite is **provisional**: it was never formally frozen, so treat the scores as one careful measurement.

The tasks themselves are not published (private corpus).

## Language hygiene (long texts)

80 long Czech/Slovak generations per variant (with and without thinking, random seeds). We count texts that contain
foreign-script characters and check for loops and truncation. We also compared against the same model on hosted APIs
to see whether the leakage is a model trait or comes from quantization.
