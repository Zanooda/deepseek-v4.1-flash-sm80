#!/bin/bash
# Entry point for DeepSeek-V4.1-Flash-1017 on 8x CMP 170HX (SM80, PCIe Gen4 x16).
#
# Defaults: port 8099, served model name "dsv41", 1M context (1048576),
# model path /models/DeepSeek-V4.1-Flash-1017 (override with --model or DSV41_MODEL).
#
# Examples:
#   ./run.sh                                        # Default: TP4/PP2 + DSpark K=5
#   ./run.sh --plain                                # TP4/PP2 plain decode (no spec decode)
#   ./run.sh --humming                              # TP4/PP2 with Humming SM80 W4A16 MoE
#   ./run.sh --model /path/to/DeepSeek-V4.1-Flash   # Custom model directory
#   DSV41_TP=8 ./run.sh                             # TP8/PP1 (GPU Engram + DSpark + CuTe P2P)
#   ./run.sh --profile                              # Opt-in /start_profile torch traces
#   DSV41_DRY_RUN=1 ./run.sh                        # Print docker run argv, touch nothing
set -euo pipefail
cd "$(dirname "$0")"

TP="${DSV41_TP:-}"
PP="${DSV41_PP:-}"
if [ -z "$TP" ] && [ -z "$PP" ]; then
  TP=4 PP=2
elif [ -z "$TP" ]; then
  case "$PP" in
    1) TP=8 ;; 2) TP=4 ;;
    *) echo "ERROR: DSV41_PP must be 1 or 2 (got $PP)." >&2; exit 2 ;;
  esac
elif [ -z "$PP" ]; then
  case "$TP" in
    4) PP=2 ;; 8) PP=1 ;;
    *) echo "ERROR: DSV41_TP must be 4 or 8 (got $TP)." >&2; exit 2 ;;
  esac
fi

case "$TP:$PP" in
  4:2) exec bash "launch/run-v41-tp4pp2.sh" "$@" ;;
  8:1) exec bash "launch/run-v41-tp8.sh" "$@" ;;
  *) echo "ERROR: supported topologies are TP=4 PP=2 or TP=8 PP=1 (got TP=$TP PP=$PP)." >&2; exit 2 ;;
esac
