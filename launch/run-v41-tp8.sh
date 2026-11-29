#!/bin/bash
# TP8/PP1 profile on all-Gen4-x16 PCIe with upstream PR #66497 SM80 CuTe stack:
# - Both Engram tables resident in GPU HBM (~24.6 GiB/GPU, zero-transient streamed)
# - Switch-local ring order: 0,1,2,3,4,5,6,7 (keeps {0,1},{2,3},{4,5},{6,7} adjacent)
# - DSpark K=5 + Fused Markov enabled by default (pass --plain to disable, or
#   DSV41_ADAPTIVE_VERIFY=1 to test adaptive verification on TP8/PP1)
# - CuTe TwoShotAllReduce + Lamport AllGather over PCIe BAR1 P2P
set -euo pipefail
export DSV41_TP=8
export DSV41_PP=1
export VLLM_PP_LAYER_PARTITION="40"
export DSV41_GPUS="${DSV41_GPUS:-0,1,2,3,4,5,6,7}"
export DSV41_ENGRAM="${DSV41_ENGRAM:-gpu}"
export DSV41_ENGRAM_STREAM_LOAD="${DSV41_ENGRAM_STREAM_LOAD:-1}"
export DSV41_MOE_BACKEND="${DSV41_MOE_BACKEND:-marlin}"
export DSV41_PCIE_P2P="${DSV41_PCIE_P2P:-1}"
export DSV41_SPEC="${DSV41_SPEC:-1}"
export DSV41_SPEC_TOKENS="${DSV41_SPEC_TOKENS:-5}"
export DSV41_MAX_SEQS="${DSV41_MAX_SEQS:-32}"
export DSV41_BATCH_TOKENS="${DSV41_BATCH_TOKENS:-8192}"
export DSV41_PREFILL_THRESHOLD="${DSV41_PREFILL_THRESHOLD:-4096}"
export DSV41_SPREAD_DECODE=0
export DSV41_MIXED_PREFILL_TOKENS="${DSV41_MIXED_PREFILL_TOKENS:-512}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
exec bash "$(dirname "$0")/run-v41.sh" "$@"
