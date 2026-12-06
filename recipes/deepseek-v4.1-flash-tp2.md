# DeepSeek V4.1 Flash, 2× DGX Spark: launch outline

This is how we launched it in our tests, not a turnkey script. It follows the community recipe
[sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41) (commit `cc59c36`) with the
prebuilt image from [HeNryous/deepseek-v41-1017-dgx-spark](https://github.com/HeNryous/deepseek-v41-1017-dgx-spark).
Below is the launch we used for the 12-sequence profile; the fork's environment switches are listed in full. They
are specific to this image version; re-check them against the recipe if you use a different image.

## Variables used below (set on each node)

```bash
IMAGE=ghcr.io/henryous/deepseek-v41-1017-dgx-spark@sha256:53354192b2326c1eed784b30a7ac64ed66db9c71b263e717fc2a4c5a525957ec   # tag v32, pinned by digest
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark
CACHE_DIR=/path/to/dsv41-cache                            # mounted at /root/.cache for JIT and serve
```

## Prerequisites (both nodes)

1. **Image:** `ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v32`. Pull it by digest on both nodes (`docker pull "$IMAGE"`) and check
   `docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'` on both.
2. **Weights on local SSD:** the EXL3 2.75 bpw quantization
   (`HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark`, revision `f53132c`) plus the two Engram shards
   (47 and 48 of 48) from `deepseek-ai/DeepSeek-V4.1-Flash-1017` (revision `1bae0e1`), assembled into one directory as
   the image's README describes. About 400 GB per node; identical files on both nodes (we compare SHA256 of every file).
3. **Markov token table** `data/dspark/markov_top_tokens.json` from the recipe at the same commit, copied into the
   cache directory you mount at `/root/.cache`. The server refuses to start without it.
4. **JIT pre-build** of the fork's extensions on both nodes, with the same image, cache mount and build flags as for
   serving (building with weights loaded can run out of memory):

   ```bash
   docker run --rm --gpus all -v "$CACHE_DIR:/root/.cache" \
     -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions -e MAX_JOBS=4 -e EXL3_SMOE_FLAGS=-DSMOE_RUNFLAGS=1 \
     --entrypoint python3 "$IMAGE" -c 'from vllm_exl3_moe import tf_experts as t, mrow, rdma, mhc, router, smoe, l2pf; t._ext(); mrow.ext(); rdma.ext(); mhc.ext(); router.ext(); smoe.ext(); l2pf.ext()'
   ```
5. **Network:** direct cables on both ConnectX-7 ports, a separate subnet per port (example: `10.0.0.0/24`,
   `10.0.1.0/24`), MTU 9000. Find the RoCE v2 IPv4 GID index with `show_gids`. With `--ipc host` the container uses
   the host's `/dev/shm`; check its size with `df -h /dev/shm`.
6. Nothing else running, then once: `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` (see [../hardware.md](../hardware.md)).

## Launch (run on each node, worker first)

Save the fork's switches as `recipe.env` next to where you run `docker run` (identical on both nodes;
`EXL3_CPU_PIN` and `VLLM_DSV41_OFFLOAD_IO_CPUS` assume the GB10's 20 cores):

```
VLLM_EXL3_MOE_PARALLEL_GROUPS=1
EXL3_MOE_COOP_WIDE=1
EXL3_INT8_GEMV=0
VLLM_DSPARK_DEPTH_POLICY=conf
VLLM_DSPARK_DRAFT_MS=0
VLLM_DSPARK_MARKOV_CACHE=/root/.cache/markov_top_tokens.json
EXL3_L2PF=attn,moe,next
EXL3_RDMA_AR=1
VLLM_SHORT_CTX_BOUNDS=512,1025
EXL3_ROUTER=1
EXL3_L2PF_HC=1
VLLM_DSPARK_LOCAL_ARGMAX=1
VLLM_DSV41_MHC_OVERLAP=1
VLLM_ENGRAM_DISK_SPIN_MS=1000
EXL3_MROW_GROUPED=1
VLLM_EXL3_MOE_TF_PROMPT=1
TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions
VLLM_DSPARK_ROUND_MS=33.26,36.33,38.91,42.23,46.03,48.15
VLLM_PREFILL_EVERY_N_STEPS=100000
VLLM_PREFILL_THROTTLE_MIN_PRIO=5
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
NCCL_PROTO=^LL128
NCCL_CUMEM_ENABLE=0
NCCL_CUMEM_HOST_ENABLE=0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VLLM_INDEXER_TP_SHARD_MIN_ROWS=2048
EXL3_RDMA_CPU=14
EXL3_RDMA_AG=1
EXL3_RDMA_AG_MAX_KB=3072
VLLM_EXL3_HEAD_MROW=1
EXL3_HEAD_MROW_MAX_ROWS=8
VLLM_EXL3_MROW_MAX_ROWS=32
EXL3_MROW32_VARIANT=ring
EXL3_MROW32_MIN_ROWS=9
VLLM_MOE_GATE_FIRST=1
VLLM_EXL3_MOE_SMOE_SHARED=1
VLLM_DSV41_MHC_FUSED_POST=2
VLLM_DSV41_MHC_OVERLAP_MAX_TOKENS=24
VLLM_DSV41_ADAPTIVE_K=1
VLLM_DSV41_AK_MARGIN=1.0
VLLM_DSV41_AK_MIN=2
VLLM_DSV41_AK_HI=1.6
VLLM_DSV41_AK_MAX_REQS=4
VLLM_DSV41_KV_PAIR=3
VLLM_DSV41_KV_SWA_FILL=1
VLLM_DSV41_INDEXER_DEFER=1
VLLM_EXL3_MOE_SPLIT_MAX_TOKENS=63
EXL3_CPU_PIN=5-9,15-19
VLLM_DSV41_MARKOV_FUSED=1
VLLM_DSV41_VOR_FUSED=1
VLLM_DSV41_BG_DEPTH=0
VLLM_DSV41_BG_PAUSE_PRIO=10
VLLM_DSV41_FG_WAIT_THROTTLE=1
VLLM_DSV41_BG_LPT_SOLO=1
VLLM_DSV41_REPLAY_SKIP=1
VLLM_DSV41_ENGRAM_LOOKAHEAD=4096
VLLM_INDEXER_PREFILL_BUFFER_FACTOR=4
VLLM_DSV41_DROP_MTP_BUFFER=1
VLLM_EXL3_TF_PROMPT_TRANSIENT=1
VLLM_EXL3_TF_PROMPT_ALIAS=1
VLLM_DSV41_KV_CRC=1
VLLM_DSV41_OFFLOAD_EXPANDABLE_OK=1
VLLM_DSV41_OFFLOAD_MULTINODE=1
VLLM_DSV41_OFFLOAD_LOAD_FRACTION=0.45
VLLM_DSV41_OFFLOAD_IO_CPUS=0-4,10-13
```

Then, with the variables from the top of this page plus the per-node ones below (`markov_top_tokens.json` must be in
`$CACHE_DIR`):

```bash
RANK=1                                                    # 1 on the worker (start first), 0 on the head
HEAD_FABRIC_IP=10.0.0.1                                   # head's address on the first fabric port
THIS_NODE_FABRIC_IP=10.0.0.2                              # this node's address on the first fabric port
FABRIC_IF=YOUR_FABRIC_IF                                 # interface of the first fabric port (ip -br link)
HCAS=YOUR_RDMA_DEV1,YOUR_RDMA_DEV2                        # both RDMA devices (ibv_devices)
GID=3                                                     # RoCE v2 IPv4 GID index from show_gids
FABRIC_RANGE=10.0.0.0/23                                  # covers both fabric subnets
MASTER_PORT=29500
API_PORT=8000
ROLE_ARGS=(); [ "$RANK" = 1 ] && ROLE_ARGS=(--headless)

docker run -d --name dsv41 --restart no --gpus all --network host --ipc host --shm-size 64g \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband \
  -v "$MODEL_DIR:$MODEL_DIR:ro" -v "$CACHE_DIR:/root/.cache" \
  --env-file recipe.env \
  -e MAX_JOBS=4 -e EXL3_SMOE_FLAGS=-DSMOE_RUNFLAGS=1 \
  -e VLLM_HOST_IP="$THIS_NODE_FABRIC_IP" -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_DISABLED_KERNELS=FlashInferCutlassMxfp8LinearKernel \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA="$HCAS" -e EXL3_RDMA_DEVICES="$HCAS" \
  -e NCCL_IB_GID_INDEX="$GID" -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ADDR_RANGE="$FABRIC_RANGE" \
  -e NCCL_SOCKET_IFNAME="$FABRIC_IF" -e GLOO_SOCKET_IFNAME="$FABRIC_IF" -e TP_SOCKET_IFNAME="$FABRIC_IF" -e MN_IF_NAME="$FABRIC_IF" \
  -e NCCL_NVLS_ENABLE=0 -e NCCL_CROSS_NIC=0 -e NCCL_IB_MERGE_NICS=0 -e NCCL_MIN_NCHANNELS=4 -e NCCL_MAX_NCHANNELS=4 \
  -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  --entrypoint vllm "$IMAGE" serve "$MODEL_DIR" --served-model-name DeepSeek-V4.1-Flash \
  --host 127.0.0.1 --port "$API_PORT" \
  --tensor-parallel-size 2 --distributed-executor-backend mp --nnodes 2 --node-rank "$RANK" \
  --master-addr "$HEAD_FABRIC_IP" --master-port "$MASTER_PORT" \
  --max-model-len 131072 --max-num-seqs 12 --max-num-batched-tokens 2048 --long-prefill-token-threshold 170 \
  --gpu-memory-utilization 0.86 --load-format auto --kv-cache-memory-bytes 3758096384 --kv-cache-dtype fp8 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"disk_offload":true,"disk_threads":256}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[3,4,5,6,8,9,10,12,15,16,18,20,22,24,27,28,30,32],"max_cudagraph_capture_size":32}' \
  --kernel-config '{"enable_flashinfer_autotune":false}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,4,5],[5,8,3],[9,10,2],[11,12,1]]}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \
  --limit-mm-per-prompt '{"image":0}' --mm-processor-cache-gb 0 \
  --scheduling-policy priority --enable-prompt-tokens-details "${ROLE_ARGS[@]}"
```

The example addresses, interface names and GID are placeholders; use your own.

The 12-sequence profile needs the extended speculative schedule and graph capture sizes above; the recipe's default
launcher allows at most 8 sequences.

## Order of operations

1. Start rank 1 (worker), then rank 0 (head).
2. Wait for `GET /health` on the head (`127.0.0.1:$API_PORT`); a successful `docker run` is not readiness.
   In our runs this took about 6–6.5 minutes.
3. Check the NCCL log on both nodes for IB transport (not sockets), then send one streamed chat request and one
   tool-call request.
4. To restart: `docker stop dsv41 && docker rm dsv41` on both nodes, then start again in the same order.

Tool calls: the stock v32 tool parser works, but streamed tool-argument chunks differ from what some clients expect.
We use a small local parser change for incremental tool arguments; check your client before relying on streaming tools.
