#!/bin/bash
# Core launcher for DeepSeek-V4.1-Flash-1017 on 8x CMP 170HX (SM80, 80 GiB,
# PCIe Gen4 x16, BAR1 P2P) using upstream vLLM nightly (PR #66497 SM80 CuTe
# DSL stack) + minimal Python overlays from ./overlay/vllm.
#
# Default OpenAI-compatible serving contract:
#   - container name: dsv41
#   - port:           8099 -> 8000
#   - served model:   dsv41
#   - max context:    1048576 (1M)
#   - parsers:        deepseek_v41 tool + reasoning, prompt_tokens_details, 16 images
#   - weights:        native unmodified DeepSeek-V4.1-Flash checkpoint (--model / DSV41_MODEL)
#
# Usage:
#   launch/run-v41.sh --model <path> [--plain | --dspark] [--humming | --marlin]
#                     [--maxlen N] [--engram cpu|gpu]
#                     [--profile] [--profile-dir DIR] [--profile-iters N]
#                     [--profile-stacks] [--dry-run]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMG="${DSV41_IMAGE:-vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c}"
VLLM_SITE_DIR="${DSV41_VLLM_SITE_DIR:-/usr/local/lib/python3.14/dist-packages/vllm}"
OVERLAY_DIR="${DSV41_OVERLAY_DIR:-$REPO_ROOT/overlay/vllm}"
MODEL="${DSV41_MODEL:-/models/DeepSeek-V4.1-Flash-1017}"

MAXLEN="${DSV41_MAXLEN:-1048576}"
PORT="${DSV41_PORT:-8099}"
SERVED_NAME="${DSV41_SERVED_NAME:-dsv41}"
CONTAINER_NAME="${DSV41_CONTAINER_NAME:-dsv41}"

TP="${DSV41_TP:-4}"
PP="${DSV41_PP:-2}"
PARTITION="${VLLM_PP_LAYER_PARTITION:-}"
# Keep physical PCIe switch pairs {0,1}/{2,3} and {4,5}/{6,7} inside the same TP group.
GPUS="${DSV41_GPUS:-0,1,2,3,4,5,6,7}"

MEMUTIL="${DSV41_MEMUTIL:-0.95}"
MAXSEQS="${DSV41_MAX_SEQS:-32}"
BATCH_TOKENS="${DSV41_BATCH_TOKENS:-8192}"
PREFILL_THRESHOLD="${DSV41_PREFILL_THRESHOLD:-4096}"
BLOCK_SIZE="${DSV41_BLOCK_SIZE:-128}"
KV_DTYPE="${DSV41_KV_DTYPE:-auto}"  # auto -> 288 B nvfp4_ds_mla compressed KV + 68 B MXFP4 indexer on SM80
MOE_BACKEND="${DSV41_MOE_BACKEND:-marlin}"  # marlin (fused DeferringMarlinExperts + 64-col) | humming (SM80 W4A16)

ENGRAM_MODE="${DSV41_ENGRAM:-cpu}"          # cpu (THP mmap + cudaHostRegister, ~189 GiB) | gpu (HBM)
ENGRAM_THP="${DSV41_ENGRAM_THP:-1}"         # 1 = exact-size THP + cudaHostRegister (avoids 264 GiB pin_memory rounding)
ENGRAM_STREAM="${DSV41_ENGRAM_STREAM_LOAD:-1}"
ENGRAM_GPU_LAYERS="${DSV41_ENGRAM_GPU_LAYERS:-}"

PCIE_P2P="${DSV41_PCIE_P2P:-1}"             # 1 = unlock PR #66497 AmpereAllReduce / AmpereAllGather over PCIe BAR1 P2P
SPREAD="${DSV41_SPREAD_DECODE:-$((PP > 1 ? 8 : 0))}"
SPREAD_ADAPTIVE="${DSV41_SPREAD_ADAPTIVE:-1}"
MIXED_PREFILL_TOKENS="${DSV41_MIXED_PREFILL_TOKENS:-512}"
BREAKABLE="${DSV41_BREAKABLE_CUDAGRAPH:-1}"
# Prevent Hyper-Q false dependencies between blocking PP NCCL streams and the
# 8-stream AttnMetadataCudaGraphs + 5-stream decode CUDA graph (default 8 HW
# queues guarantees a head-of-line stall on PP0/PP1 at every decode step).
CUDA_MAX_CONN="${DSV41_CUDA_MAX_CONNECTIONS:-32}"
NCCL_HIGH_PRIO="${DSV41_NCCL_HIGH_PRIORITY:-1}"

# Speculative decoding: OFF by default for saturated high-concurrency throughput;
# pass --dspark or DSV41_SPEC=1 for DSpark K=5 + Fused Markov (default on SM80).
SPEC_ENABLED="${DSV41_SPEC:-0}"
SPEC_TOKENS="${DSV41_SPEC_TOKENS:-5}"
ADAPTIVE_VERIFY="${DSV41_ADAPTIVE_VERIFY:-0}"

CACHE_DIR="${DSV41_CACHE_DIR:-$HOME/.cache/dsv41}"
PROFILE="${DSV41_PROFILE:-0}"
PROFILE_DIR="${DSV41_PROFILE_DIR:-$HOME/dsv41-prof}"
PROFILE_ITERS="${DSV41_PROFILE_MAX_ITERS:-6}"
PROFILE_STACK="${DSV41_PROFILE_STACK:-0}"
PROFILE_FRONTEND="${DSV41_PROFILE_FRONTEND:-0}"
DRY="${DSV41_DRY_RUN:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --model)          MODEL="$2"; shift 2 ;;
    --plain)          SPEC_ENABLED=0; shift ;;
    --dspark)         SPEC_ENABLED=1; shift ;;
    --marlin)         MOE_BACKEND=marlin; shift ;;
    --humming)        MOE_BACKEND=humming; shift ;;
    --maxlen)         MAXLEN="$2"; shift 2 ;;
    --engram)         ENGRAM_MODE="$2"; shift 2 ;;
    --profile)        PROFILE=1; shift ;;
    --profile-dir)    PROFILE=1; PROFILE_DIR="$2"; shift 2 ;;
    --profile-iters)  PROFILE=1; PROFILE_ITERS="$2"; shift 2 ;;
    --profile-stacks) PROFILE=1; PROFILE_STACK=1; shift ;;
    --dry-run)        DRY=1; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

# ---- validate topology & partition -----------------------------------------------
if ! [[ "$TP" =~ ^(1|2|4|8)$ && "$PP" =~ ^(1|2|4|8)$ ]] || (( TP * PP != 8 )); then
  echo "ERROR: DSV41_TP * DSV41_PP must equal 8 (got TP=$TP PP=$PP)." >&2
  exit 1
fi
if [ -z "$PARTITION" ]; then
  PARTITION="$(IFS=,; parts=(); for ((i=0; i<PP; i++)); do parts+=("$((40 / PP))"); done; echo "${parts[*]}")"
fi
IFS=, read -r -a LAYERS <<< "$PARTITION"
SUM=0
for n in "${LAYERS[@]}"; do
  if ! [[ "$n" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: invalid VLLM_PP_LAYER_PARTITION=$PARTITION" >&2
    exit 1
  fi
  SUM=$((SUM + n))
done
if (( ${#LAYERS[@]} != PP || SUM != 40 )); then
  echo "ERROR: VLLM_PP_LAYER_PARTITION=$PARTITION must have $PP stages summing to 40." >&2
  exit 1
fi
if [ "$SPEC_ENABLED" = "1" ] && (( PP > 1 )) && (( LAYERS[PP-1] < 4 )); then
  echo "ERROR: DSpark requires at least 4 layers on the last PP stage (aux layers 37..39)." >&2
  exit 1
fi
if [ "$SPEC_ENABLED" = "1" ] && [ "$PP" = "2" ] && [ "$PARTITION" != "20,20" ]; then
  echo "ERROR: DSpark with PP=2 requires VLLM_PP_LAYER_PARTITION=20,20 (cross-stage cache relay does not support spec decode)." >&2
  exit 1
fi
if [ "$ADAPTIVE_VERIFY" = "1" ] && (( PP > 1 )); then
  echo "ERROR: DSV41_ADAPTIVE_VERIFY=1 requires PP=1 (e.g. DSV41_TP=8)." >&2
  exit 1
fi
if [ "$BLOCK_SIZE" != "128" ]; then
  echo "ERROR: SM80 DeepSeek-V4.1 requires --block-size 128 (got $BLOCK_SIZE)." >&2
  exit 1
fi

# ---- pin exact GPU rank order by UUID --------------------------------------------
IFS=, read -r -a GPU_LIST <<< "$GPUS"
if (( ${#GPU_LIST[@]} != 8 )); then
  echo "ERROR: DSV41_GPUS must list 8 GPUs (got: $GPUS)." >&2
  exit 1
fi
DEVICE_ENV=()
if [ "${DSV41_PIN_DEVICE_ORDER:-1}" = "1" ]; then
  declare -A UUID_BY_INDEX KNOWN_UUID SEEN_UUID
  while IFS=, read -r idx uuid; do
    UUID_BY_INDEX["$idx"]="${uuid// /}"
    KNOWN_UUID["${uuid// /}"]=1
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  CUDA_GPUS=""
  for gpu in "${GPU_LIST[@]}"; do
    if [[ "$gpu" =~ ^[0-9]+$ ]]; then
      uuid="${UUID_BY_INDEX[$gpu]:-}"
    elif [[ "$gpu" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
      uuid=""
      [ -z "${KNOWN_UUID[$gpu]:-}" ] || uuid="$gpu"
    else
      uuid=""
    fi
    if [ -z "$uuid" ] || [ -n "${SEEN_UUID[$uuid]:-}" ]; then
      echo "ERROR: unknown or duplicate GPU in DSV41_GPUS: $gpu" >&2
      exit 1
    fi
    SEEN_UUID["$uuid"]=1
    CUDA_GPUS="${CUDA_GPUS:+$CUDA_GPUS,}$uuid"
  done
  DEVICE_ENV=(-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$CUDA_GPUS")
fi

# ---- verify local checkpoint, image, and overlays --------------------------------
if [ -z "$MODEL" ]; then
  echo "ERROR: model path not set. Pass --model <path> or set DSV41_MODEL=/path/to/DeepSeek-V4.1-Flash-1017." >&2
  exit 1
fi
if [ ! -d "$MODEL" ]; then
  echo "ERROR: model directory not found: $MODEL" >&2
  exit 1
fi
MODEL="$(cd "$MODEL" && pwd)"
if [ ! -f "$MODEL/model.safetensors.index.json" ]; then
  echo "ERROR: $MODEL is not a local DeepSeek-V4.1-Flash checkpoint." >&2
  exit 1
fi
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  echo "ERROR: Docker image $IMG not found locally. Pull it first:" >&2
  echo "       docker pull $IMG" >&2
  exit 1
fi
if [ ! -d "$OVERLAY_DIR" ]; then
  echo "ERROR: overlay directory $OVERLAY_DIR not found." >&2
  exit 1
fi
OVERLAY_DIR="$(cd "$OVERLAY_DIR" && pwd)"

OVERLAY_MOUNTS=()
while IFS= read -r -d '' file; do
  rel="${file#"$OVERLAY_DIR"/}"
  OVERLAY_MOUNTS+=(-v "$file:$VLLM_SITE_DIR/$rel:ro")
done < <(find "$OVERLAY_DIR" -type f -name '*.py' -print0 | sort -z)
OVERLAY_COUNT=$(( ${#OVERLAY_MOUNTS[@]} / 2 ))
echo "mounting $OVERLAY_COUNT patched Python overlay file(s) over $IMG"

# ---- build Engram, Spec, Cache, Profiler, and NCCL args --------------------------
case "$ENGRAM_MODE" in
  cpu)
    if [ "$ENGRAM_THP" = "1" ]; then
      ENGRAM_JSON='{"cpu_offload":true,"use_thp":true}'
    else
      ENGRAM_JSON='{"cpu_offload":true,"use_thp":false}'
    fi
    ;;
  gpu)
    ENGRAM_JSON='{"cpu_offload":false}'
    ;;
  *)
    echo "ERROR: DSV41_ENGRAM must be 'cpu' or 'gpu' (got: $ENGRAM_MODE)." >&2
    exit 1
    ;;
esac

SPEC_ARGS=()
if [ "$SPEC_ENABLED" = "1" ]; then
  if [ "$ADAPTIVE_VERIFY" = "1" ]; then
    SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_TOKENS,\"enable_adaptive_verification\":true}"
  else
    SPEC_JSON="{\"method\":\"dspark\",\"num_speculative_tokens\":$SPEC_TOKENS}"
  fi
  SPEC_ARGS=(--speculative-config "$SPEC_JSON")
fi

CACHE_MOUNTS=()
CACHE_ENV=()
if [ -n "$CACHE_DIR" ]; then
  [[ "$CACHE_DIR" = /* ]] || CACHE_DIR="$PWD/$CACHE_DIR"
  CACHE_MOUNTS=(
    -v "$CACHE_DIR/triton:/root/.triton"
    -v "$CACHE_DIR/tilelang:/root/.tilelang"
    -v "$CACHE_DIR/torch:/root/.cache/torch"
    -v "$CACHE_DIR/cute_dsl:/root/.cache/cute_dsl"
    -v "$CACHE_DIR/humming:/root/.cache/humming"
  )
  CACHE_ENV=(-e CUTE_DSL_CACHE_DIR=/root/.cache/cute_dsl)
fi

ENGRAM_ENV=(-e VLLM_DSV41_ENGRAM_STREAM_LOAD="$ENGRAM_STREAM")
if [ -n "$ENGRAM_GPU_LAYERS" ]; then
  ENGRAM_ENV+=(-e VLLM_DSV41_ENGRAM_GPU_LAYERS="$ENGRAM_GPU_LAYERS")
fi

PROF_MOUNTS=()
PROF_ARGS=()
PROF_SUMMARY=""
if [ "$PROFILE" = "1" ]; then
  if ! [[ "$PROFILE_ITERS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: DSV41_PROFILE_MAX_ITERS / --profile-iters must be a non-negative integer (got: $PROFILE_ITERS)." >&2
    exit 1
  fi
  [[ "$PROFILE_DIR" = /* ]] || PROFILE_DIR="$PWD/$PROFILE_DIR"
  PROF_MOUNTS=(-v "$PROFILE_DIR:/profiling")
  STACK=false; [ "$PROFILE_STACK" = "1" ] && STACK=true
  IGNORE_FRONTEND=true; [ "$PROFILE_FRONTEND" = "1" ] && IGNORE_FRONTEND=false
  PROF_ARGS=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/profiling\",\"max_iterations\":$PROFILE_ITERS,\"torch_profiler_with_stack\":$STACK,\"ignore_frontend\":$IGNORE_FRONTEND}")
  PROF_SUMMARY=", profile=torch(dir=$PROFILE_DIR,max_iters=$PROFILE_ITERS,stack=$STACK)"
fi

NCCL_ENV=()
for _v in $(compgen -e | grep '^NCCL_' || true); do
  NCCL_ENV+=(-e "$_v=${!_v}")
done

EXTRA_ARGS=()
if [ -n "${DSV41_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${DSV41_EXTRA_ARGS})
fi

# Note: vllm/vllm-openai sets ENTRYPOINT ["vllm", "serve"], so model & flags
# are passed directly as container arguments.
RUN_ARGS=(
  run -d --name "$CONTAINER_NAME" --runtime=nvidia
  -e NVIDIA_VISIBLE_DEVICES="$GPUS"
  "${DEVICE_ENV[@]}"
  "${NCCL_ENV[@]}"
  "${CACHE_ENV[@]}"
  "${ENGRAM_ENV[@]}"
  -e HF_HUB_OFFLINE=1
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -e CUTE_DSL_ARCH=sm_80
  -e VLLM_PP_LAYER_PARTITION="$PARTITION"
  -e VLLM_USE_BREAKABLE_CUDAGRAPH="$BREAKABLE"
  -e VLLM_DSV41_PCIE_P2P="$PCIE_P2P"
  -e VLLM_DSV41_SPREAD_DECODE="$SPREAD"
  -e VLLM_DSV41_SPREAD_ADAPTIVE="$SPREAD_ADAPTIVE"
  -e VLLM_DSV41_MIXED_PREFILL_TOKENS="$MIXED_PREFILL_TOKENS"
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_MAX_CONN"
  -e TORCH_NCCL_HIGH_PRIORITY="$NCCL_HIGH_PRIO"
  -e PYTHONUNBUFFERED=1
  -v "$MODEL:/model:ro"
  "${OVERLAY_MOUNTS[@]}"
  "${CACHE_MOUNTS[@]}"
  "${PROF_MOUNTS[@]}"
  --shm-size=16g
  -p "$PORT:8000"
  "$IMG"
  /model
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  --kv-cache-dtype "$KV_DTYPE"
  --block-size "$BLOCK_SIZE"
  --max-model-len "$MAXLEN"
  --max-num-batched-tokens "$BATCH_TOKENS"
  --long-prefill-token-threshold "$PREFILL_THRESHOLD"
  --gpu-memory-utilization "$MEMUTIL"
  --max-num-seqs "$MAXSEQS"
  --trust-remote-code
  --engram-config "$ENGRAM_JSON"
  --moe-backend "$MOE_BACKEND"
  --enable-auto-tool-choice
  --tool-call-parser deepseek_v41
  --reasoning-parser deepseek_v41
  --enable-prompt-tokens-details
  --limit-mm-per-prompt "${DSV41_MM_LIMIT:-{\"image\":16}}"
  --no-enable-flashinfer-autotune
  "${SPEC_ARGS[@]}"
  "${EXTRA_ARGS[@]}"
  "${PROF_ARGS[@]}"
)

if [ "$DRY" = "1" ]; then
  printf '+ docker'
  printf ' %q' "${RUN_ARGS[@]}"
  echo
  exit 0
fi

if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR/triton" "$CACHE_DIR/tilelang" "$CACHE_DIR/torch" "$CACHE_DIR/cute_dsl" "$CACHE_DIR/humming"
fi
if [ "$PROFILE" = "1" ]; then
  mkdir -p "$PROFILE_DIR"
fi
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  docker stop -t 60 "$CONTAINER_NAME" >/dev/null
  docker rm "$CONTAINER_NAME" >/dev/null
fi
docker "${RUN_ARGS[@]}" >/dev/null
echo "launched $CONTAINER_NAME on :$PORT (image=$IMG, TP=$TP PP=$PP partition=$PARTITION, kv=$KV_DTYPE, moe=$MOE_BACKEND, engram=$ENGRAM_MODE, spec=${SPEC_ENABLED}, pcie_p2p=$PCIE_P2P, spread=${SPREAD}/adaptive=${SPREAD_ADAPTIVE}, mixed_prefill=${MIXED_PREFILL_TOKENS}, maxlen=$MAXLEN${PROF_SUMMARY})"
