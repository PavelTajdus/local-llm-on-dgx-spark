# Hardware

## DGX Spark basics

- NVIDIA GB10 (Grace Blackwell), **128 GB unified memory** shared by CPU and GPU, roughly 273 GB/s memory bandwidth.
- ConnectX-7 with two 200 Gb/s ports. Two Sparks can be linked directly with cables, no switch needed.
- Decode speed is bound by memory bandwidth, so **MoE models with few active parameters** (3–4B active) are the sweet
  spot for one Spark. Dense 30B-class models work but are much slower per user.

## Setup A: one Spark, ~35B MoE model + retrieval models (measured example)

| Component | Configured budget | Observed |
|---|---|---|
| Qwen 4 35B A3B FP8, vLLM, 262k context, 8 sequences, FP8 KV cache | `--gpu-memory-utilization 0.78` | – |
| Embedding model (pplx-embed-v1 0.6B, small custom server) | 6 GiB allocator cap | 2.2–2.8 GiB CUDA, ~4.5 GiB total RAM |
| Reranker (bge-reranker-v2-m3, vLLM pooling runner) | `--gpu-memory-utilization 0.05` (~6 GiB) | – |
| Host after everything started | – | ~21 GiB `MemAvailable` |

Lessons:
- `--gpu-memory-utilization` is a per-instance budget on shared physical memory. Start the small models first and
  check `MemAvailable` under load before raising the LLM's budget.
- With MTP speculative decoding, utilization 0.68 was not enough KV cache for a 262k context; 0.78 was.
- `--oom-score-adj 900` on the LLM container makes the kernel prefer it as an OOM victim. It does not prevent host-wide
  memory pressure.

## Setup B: two Sparks, tensor parallel 2

- Two Sparks connected back to back on both 200 Gb/s ports (two rails), RoCE v2, MTU 9000, NCCL over IB verbs.
  Check in the NCCL log (`NCCL_DEBUG=INFO`) that it selected IB and not sockets.
- DeepSeek V4.1 Flash, EXL3 2.75 bpw, `--tensor-parallel-size 2 --nnodes 2`, 131k context, 12 sequences.
- The checkpoint is **about 400 GB on disk on each node**. Engram tables are offloaded to CPU and disk, so the
  GPU-resident part fits into 2 × 128 GB. Keep the model on a local SSD of each node (not NFS): Engram reads from disk
  at runtime.
- Start order: worker (rank 1) first, then head (rank 0). From start to a healthy API: about 6–6.5 minutes.

## Gotchas we hit

- **Page cache vs. CUDA on unified memory.** After copying or hashing hundreds of GB, `MemAvailable` looks fine, but
  CUDA may not get memory back from the file cache in time and the model fails to allocate or gets OOM-killed. Before
  starting a model after such large file operations, we drop caches once as root
  (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`). This is host-wide: never do it while a model with disk-backed
  state (Engram) is running, and avoid large file copies next to a running model.
- **Memory watchdogs should act on measured memory.** Base any automatic stop on low `MemAvailable`, not on indirect
  signals.
- **Kernel JIT on first requests.** With the images we used, Triton/FlashInfer kernels compiled during the first
  requests after a restart (4–11 s time to first token). Persisting `/root/.cache` and `/root/.triton` to the host and
  sending a short warm-up (including one batch of 8 parallel requests) removed that in our runs.
- **Do not probe a production engine with untested request parameters.** One unsupported request parameter crashed
  the vLLM engine core for everybody. Test new parameters on a separate instance.
- **Pin versions** (image digest, `--revision <commit>`). Nightly images and model repos change under you.
