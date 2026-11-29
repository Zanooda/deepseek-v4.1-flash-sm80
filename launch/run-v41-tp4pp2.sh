#!/bin/bash
# Default TP4/PP2 throughput profile on upstream vLLM nightly (PR #66497 SM80):
# - Native DeepSeek-V4.1-Flash-1017 weights (unmodified)
# - 20,20 split (zero cross-stage KV/indexer relay, enables SWA bounded replay)
# - Switch-local GPU groups: 0,1,2,3 (PP0) / 4,5,6,7 (PP1) (override via DSV41_GPUS)
# - PR #66497 full CuTe SM80 stack: 288 B NVFP4 KV, 68 B MXFP4 indexer, CuTe
#   Sparse MLA, CuTe MXFP8 GEMV (<=24 rows) + BF16 cuBLAS prefill, Tensor-Core
#   mHC + prefill projection, fused TwoShotAllReducePostCollapse +
#   DeferringMarlinExperts + Lamport AllGather (logits/Engram/indexer) over PCIe P2P
# - Exact-size THP pinned CPU Engram (~189 GiB) + zero-transient shard streaming
# - CUTE_DSL_ARCH=sm_80 (reclaims 3.32 GiB leaked CUDA contexts)
# - Fair adaptive LRU spread-decode (fills both PP stages at C=2..16!) + 512 mixed cap
# - Hyper-Q PP=2 fix (CUDA_DEVICE_MAX_CONNECTIONS=32 + TORCH_NCCL_HIGH_PRIORITY=1)
set -euo pipefail
export DSV41_TP=4
export DSV41_PP=2
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-20,20}"
export DSV41_GPUS="${DSV41_GPUS:-0,1,2,3,4,5,6,7}"
export DSV41_ENGRAM="${DSV41_ENGRAM:-cpu}"
export DSV41_ENGRAM_THP="${DSV41_ENGRAM_THP:-1}"
export DSV41_ENGRAM_STREAM_LOAD="${DSV41_ENGRAM_STREAM_LOAD:-1}"
export DSV41_MOE_BACKEND="${DSV41_MOE_BACKEND:-marlin}"
export DSV41_PCIE_P2P="${DSV41_PCIE_P2P:-1}"
export DSV41_SPEC="${DSV41_SPEC:-1}"
export DSV41_SPEC_TOKENS="${DSV41_SPEC_TOKENS:-5}"
export DSV41_MAX_SEQS="${DSV41_MAX_SEQS:-32}"
export DSV41_BATCH_TOKENS="${DSV41_BATCH_TOKENS:-8192}"
export DSV41_PREFILL_THRESHOLD="${DSV41_PREFILL_THRESHOLD:-4096}"
export DSV41_SPREAD_DECODE="${DSV41_SPREAD_DECODE:-8}"
export DSV41_SPREAD_ADAPTIVE="${DSV41_SPREAD_ADAPTIVE:-1}"
export DSV41_MIXED_PREFILL_TOKENS="${DSV41_MIXED_PREFILL_TOKENS:-512}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
exec bash "$(dirname "$0")/run-v41.sh" "$@"
