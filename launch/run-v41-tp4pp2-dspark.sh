#!/bin/bash
# Explicit alias for TP4/PP2 (20,20) with DSpark K=5 + Fused Markov (now the
# default in run-v41-tp4pp2.sh).
set -euo pipefail
export DSV41_SPEC=1
export DSV41_SPEC_TOKENS="${DSV41_SPEC_TOKENS:-5}"
export DSV41_SPREAD_DECODE="${DSV41_SPREAD_DECODE:-8}"
export DSV41_SPREAD_ADAPTIVE="${DSV41_SPREAD_ADAPTIVE:-1}"
exec bash "$(dirname "$0")/run-v41-tp4pp2.sh" "$@"
