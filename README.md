# DeepSeek-V4.1-Flash on 8× CMP 170HX (SM80, PCIe Gen4 / BAR1 P2P)

High-throughput serving setup for unmodified native **DeepSeek-V4.1-Flash-1017** weights on **8× NVIDIA CMP 170HX (80 GiB, SM80)** using the **prebuilt official upstream vLLM nightly Docker image** (`vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`, PR #66497 native SM80 CuTe DSL backend) plus **7 minimal Python overlay patches** (`18` bind-mounted `.py` files, **zero local CUDA compilation**).

> **Hardware Note:** This setup has been tested on **8× fully unlocked CMP 170HX** cards running on **PCIe 4.0 x16** with **80 GB VRAM** and **full SM unlock** each (BAR1 P2P enabled).
>
> **Unpatched CMP 170HX at PCIe 2.0?**
> This repository uses **TP4/PP2** (and optional **TP8/PP1**) with PCIe Gen4 BAR1 P2P collectives (`AmpereAllReduce` / `AmpereAllGather`). If your CMP 170HX cards are unpatched and limited to **PCIe 2.0 / 1.1**, use the PP=8 setup instead: **[Zanooda/deepseek-v4.1-flash-cmp170hx](https://github.com/Zanooda/deepseek-v4.1-flash-cmp170hx)**.

---

## Performance (8× Fully Unlocked CMP 170HX 80 GB @ 180 W, PCIe 4.0 x16, Native 1017 Weights)

Measured on TP4/PP2 (`20,20` split, 1M max context, 288 B NVFP4 KV + 68 B MXFP4 indexer, CPU THP Engram, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `TORCH_NCCL_HIGH_PRIORITY=1`).

### Default Profile: TP4/PP2 + DSpark K=5 (`./run.sh`)
- **KV cache pool:** `25,557,189` tokens (`24.37×` 1M concurrency, zero preemptions)
- **Mean acceptance (`τ`):** `3.20` (short-ctx code), `2.41` (short-ctx prose), `3.15` (147k code)

| Metric | Short-ctx Code | Short-ctx Prose | 147k Code |
|---|---:|---:|---:|
| **Prefill (C=1)** | — | — | **10,154 t/s** |
| **Decode C=1** | **253.4 t/s** | **204.0 t/s** | **224.8 t/s** |
| **Decode C=2** | **490.0 t/s** *(245.0/req)* | **328.6 t/s** *(164.3/req)* | — |
| **Decode C=4** | **730.6 t/s** *(182.6/req)* | **602.9 t/s** *(150.7/req)* | — |
| **Decode C=8** | **1,124.8 t/s** *(140.6/req)* | **829.4 t/s** *(103.7/req)* | **990.1 t/s** *(123.8/req)* |
| **Decode C=16** | **1,564.0 t/s** *(97.8/req)* | **1,160.6 t/s** *(72.5/req)* | **1,274.9 t/s** *(79.7/req)* |

### Plain Decode Profile: TP4/PP2 (`./run.sh --plain`)
- **KV cache pool:** `27,251,799` tokens (`25.99×` 1M concurrency, content-invariant decode)

| Concurrency | Short-ctx Decode | 128k / 147k Prefill & Decode |
|---:|---:|---:|
| **C=1** | **120.4 t/s** (`7.83 ms/tok`) | **10,460 t/s** prefill (128k) / **121.3 t/s** decode |
| **C=2** | **241.0 t/s** *(120.5/req)* | — |
| **C=4** | **412.5 t/s** *(103.1/req)* | — |
| **C=8** | **761.0 t/s** *(95.1/req)* | — |
| **C=16** | **1,390.5 t/s** *(86.9/req)* | **1,055.4 t/s** *(66.0/req, 147k warm decode)* |

---

## Requirements

- **GPUs:** 8× NVIDIA CMP 170HX (80 GiB, SM80) with **PCIe Gen4** and **BAR1 P2P** peer access enabled.
  - Arrange `DSV41_GPUS` so GPUs sharing a PCIe switch stay inside the same TP4 group (default `0,1,2,3,4,5,6,7` puts `{0..3}` on PP0 and `{4..7}` on PP1).
- **Host RAM:** ≥256 GiB recommended for default CPU-offloaded Engram tables (~189 GiB exact-size THP pinned RAM, streamed with zero transient RAM spike).
- **Weights:** Local unmodified `DeepSeek-V4.1-Flash-1017` checkpoint (FP8 dense + packed FP4 experts).
- **Docker:** NVIDIA Container Toolkit (`--runtime=nvidia`) and prebuilt image:
  ```bash
  docker pull vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c
  ```

---

## Quick Start

By default, `./run.sh` loads `/models/DeepSeek-V4.1-Flash-1017` (override with `--model <path>` or `DSV41_MODEL=<path>`):

```bash
# Preview the exact docker run command without starting anything:
DSV41_DRY_RUN=1 ./run.sh

# Default: TP4/PP2 (20,20) + DSpark K=5 + Fused Markov (port 8099, model "dsv41", 1M ctx)
./run.sh

# Custom model path:
./run.sh --model /path/to/DeepSeek-V4.1-Flash-1017
```

### Common Options

```bash
# Plain decode (disable DSpark speculative decoding; useful for 16+ pure-prose streams)
./run.sh --plain

# A/B test Humming SM80 W4A16 MXFP4 MoE kernels instead of Marlin
./run.sh --humming

# Promote Engram layer 1 to GPU HBM (fits alongside NVFP4 KV on 80 GiB cards)
DSV41_ENGRAM_GPU_LAYERS=1 ./run.sh

# TP8/PP1 (both Engram tables in GPU HBM + DSpark K=5 + CuTe P2P)
DSV41_TP=8 ./run.sh
DSV41_TP=8 ./run.sh --plain

# Custom GPU order for your PCIe switch topology / custom port or container name
DSV41_GPUS=4,5,6,7,0,1,2,3 DSV41_PORT=8099 ./run.sh

# Opt-in bounded torch profiling (captures PP0 vs PP1 kernel & stream overlap)
./run.sh --profile
python3 bench/profile_pp_decode.py --concurrency 2
./run.sh   # relaunch without profiler for serving
```

### Serving Defaults

| Setting | Default | Override |
|---|---|---|
| Model directory | `/models/DeepSeek-V4.1-Flash-1017` | `--model DIR` / `DSV41_MODEL` |
| API port | `8099` (`8099 -> 8000`) | `DSV41_PORT` |
| Served model name | `dsv41` | `DSV41_SERVED_NAME` |
| Container name | `dsv41` | `DSV41_CONTAINER_NAME` |
| Max context length | `1,048,576` (1M) | `--maxlen N` / `DSV41_MAXLEN` |
| Tool & reasoning parsers | `deepseek_v41` (+ prompt token details, 16 images) | `DSV41_MM_LIMIT` |
| Kernel cache directory | `$HOME/.cache/dsv41` | `DSV41_CACHE_DIR` |
| Profile output directory | `$HOME/dsv41-prof` | `--profile-dir DIR` / `DSV41_PROFILE_DIR` |

---

## Key Technical Highlights

- **Upstream PR #66497 SM80 CuTe DSL Stack:** Native **288 B NVFP4** compressed KV + **68 B MXFP4** indexer (2× KV capacity and KV bandwidth vs. FP8), CuTe Sparse MLA, CuTe MXFP8 GEMV (`M <= 24`) + BF16 cuBLAS prefill, Tensor-Core mHC, and fused `TwoShotAllReducePostCollapse` + `DeferringMarlinExperts` + Lamport `AllGather`.
- **Hyper-Q PP=2 Serialization Fix (`CUDA_DEVICE_MAX_CONNECTIONS=32` + `TORCH_NCCL_HIGH_PRIORITY=1`):** Upstream `AttnMetadataCudaGraphs` forks 7–8 concurrent side streams alongside the 4–5 decode graph streams and 2 blocking PP NCCL streams (15–17 active streams/rank). With CUDA's default 8 hardware work queues, one metadata stream deterministically collides with `ncclDevKernel_Broadcast` / `ncclDevKernel_SendRecv`, serializing PP0 and PP1 (`0%` overlap). Raising hardware connections to 32 and isolating `c10d` NCCL streams on high-priority queues restores full PP=2 overlap (**~1.9–2.1×** aggregate decode speedup at `C=2..16`).
- **Zero GPU-0 Context Leak (`CUTE_DSL_ARCH=sm_80`):** Skips Cutlass `detect_gpu_arch` probing across workers, reclaiming 3.32 GiB of VRAM on the first visible GPU.

## Overlay Patches (`patches/` → `overlay/vllm/`)

1. **`0001-ampere-pcie-p2p-collectives.patch`** — Opt-in `VLLM_DSV41_PCIE_P2P=1` enabling PR #66497's `AmpereAllReduce` and `AmpereAllGather` over single-node PCIe BAR1 P2P with mandatory startup peer-access and peer-mapped content verification, plus `vllm.envs` registration.
2. **`0002-engram-zero-transient-shard-loader.patch`** — Streams each rank's contiguous Engram TP slice directly from local `.safetensors` shards via chunked `os.preadv` (zero ~98 GiB/rank host RAM spike) and supports optional `VLLM_DSV41_ENGRAM_GPU_LAYERS`.
3. **`0003-dspark-pp2-support.patch`** — Enables DSpark over PP=2 (`supports_aux_hidden_states_over_pp = True` when aux layers 37..39 reside on the last PP stage), loads TP-sharded `embed.weight` on non-first PP ranks, and routes draft `embed_tokens` through `AmpereAllReduce`.
4. **`0004-scheduler-adaptive-spread-decode-and-mixed-prefill.patch`** — Fair adaptive LRU `VLLM_DSV41_SPREAD_DECODE` (`ceil(C / pp_size)` fills both PP stages across `C=2..16`) and `VLLM_DSV41_MIXED_PREFILL_TOKENS=512` to keep decode responsive during large prefills.
5. **`0005-sm80-pp-relay-and-adaptive-verify.patch`** — Fixes `PipelineRelay` on SM80 to use 68 B MXFP4 `AmpereIndexerCache` (for asymmetric plain PP splits) and enables `AmpereIndexerBackend.supports_device_cpu_query_lens_mismatch()` for TP8 adaptive verification.
6. **`0006-fix-pp2-decoder-replay-at-stage-start.patch`** — Fixes an upstream vLLM `PP=2 (20,20)` startup bug where PP1 starts right at `decoder_replay_start == 20` (`_run_layers(range(20, 20))` empty-range `residual is None` assertion and `write_kv` mHC pre-delayed path).
7. **`0007-parser-malformed-tool-call-recovery.patch`** — Ports DeepSeek-V4 / V4.1 malformed tool-call recovery and streaming stability fixes onto the upstream parser engine: declared-tool-gated provisional recovery, invoke-end commit & trailing-content preservation, special-token stripping before recovery buffering, near-miss V4.1 wrapper spellings (`<｜DSML｜calls>`, `<｜DSML｜_calls>`), hybrid Anthropic-XML & plain `</parameter>` / fused-parameter healing, headless tool-call inference from declared parameter schemas, PR #62259 + #48007 unclosed/truncated DSML recovery on stream finish, PR #70619 incremental nullable-string streaming, streaming repeated-key JSON self-healing, and malformed `TOOL_PREAMBLE` text preservation (#62051).

## Verification Tools

- `tests/test_overlay_cpu.py` & `tests/test_parser_recovery.py` — CPU-only `pytest` suites verifying all 18 overlay files and patches (including malformed tool-call recovery and streaming edge cases) inside the pinned Docker image.
- `tests/verify_pcie_p2p_stress.py` — Optional 10,000-replay CUDA-graph stress test for `AmpereAllReduce` + `AmpereAllGather` over PCIe BAR1 P2P (run only when serving is stopped).
- `bench/profile_pp_decode.py` — Stdlib-only bounded torch profiler capture + PP0/PP1 wall-clock overlap and stream-collision analyzer.
