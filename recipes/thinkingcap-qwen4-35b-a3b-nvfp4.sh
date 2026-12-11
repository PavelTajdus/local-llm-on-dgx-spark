#!/usr/bin/env bash
# ThinkingCap Qwen 4 35B A3B NVFP4 on one DGX Spark (see models/thinkingcap-qwen4-35b-a3b.md).
# Our quality gate (thinking low): 1 user 70-85 tok/s, 8 users 284-298 tok/s total. Adjust paths to your machine.
set -euo pipefail
NAME=${NAME:-thinkingcap-recipe}       # docker fails if the name exists; stop it with: docker stop "$NAME"
PORT=${PORT:-8080}                     # host port, bound to localhost only
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
KCACHE=${KCACHE:-$HOME/.cache/qwen4-recipe-kernels}          # persistent kernel caches (no JIT spikes after restart)
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}
UTIL=${UTIL:-0.78}                                  # 0.68 is not enough KV for 262k context with MTP
mkdir -p "$KCACHE/root-cache" "$KCACHE/triton"
exec docker run --rm --name "$NAME" --gpus all --ipc=host --oom-score-adj 900 -p 127.0.0.1:$PORT:8000 \
  -v "$KCACHE/root-cache:/root/.cache" -v "$KCACHE/triton:/root/.triton" \
  -v "$HF_CACHE:/root/.cache/huggingface" -e VLLM_NO_USAGE_STATS=1 -e VLLM_USE_RUST_FRONTEND=1 \
  "$IMAGE" bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4 --revision 0a6ccbe978b122d85a55140a711390b56fd5b735 \
  --trust-remote-code --enable-prefix-caching --max-model-len 262144 --max-num-seqs 8 \
  --gpu-memory-utilization "$UTIL" --disable-flashinfer-autotune \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}' \
  --moe-backend marlin \
  --quantization-config '{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"nvfp4_weight_only","re:.*\\.mlp\\.shared_expert\\.(gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}' \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --async-scheduling --async-scheduling-depth 3
