#!/bin/bash
# TP4/PP2 (20,20) A/B profile using Humming SM80 W4A16 MXFP4 MoE kernels
# instead of Marlin (same native checkpoint weights, no requantization).
# Note: Humming trades away DeferringMarlinExperts finalize fusion for faster
# large-M MoE prefill GEMMs — benchmark against default Marlin on your workload.
set -euo pipefail
export DSV41_MOE_BACKEND=humming
exec bash "$(dirname "$0")/run-v41-tp4pp2.sh" "$@"
