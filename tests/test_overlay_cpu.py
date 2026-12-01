"""CPU-only verification suite for the upstream vLLM nightly overlay patches.

Runs inside `vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`
with NO GPUs attached and all overlay files bind-mounted `:ro`, verifying:
  - syntax & imports of all 12 patched files
  - vllm.envs registration (zero unknown-env warnings)
  - CUTE_DSL_ARCH=sm_80 skips detect_gpu_arch (no GPU-0 primary context leak)
  - Patch 0001: PCIe P2P opt-in logic in mhc.py & columns.py
  - Patch 0002: zero-transient Engram shard streaming + skip registration
  - Patch 0003: DSpark PP2 aux flag + TP-sharded checkpoint embed.weight loader
  - Patch 0004: adaptive fair LRU spread-decode (C=8 PP2 bubble fix!) + mixed512
  - Patch 0005: SM80 PipelineRelay 68-byte MXFP4 AmpereIndexerCache + adaptive verify
"""

from __future__ import annotations

import json
import os
import py_compile
import struct
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


OVERLAY_FILES = [
    "vllm/envs.py",
    "vllm/model_executor/model_loader/weight_utils.py",
    "vllm/models/deepseek_v41/common/engram.py",
    "vllm/models/deepseek_v41/nvidia/dspark.py",
    "vllm/models/deepseek_v41/nvidia/model.py",
    "vllm/models/deepseek_v41/nvidia/vl_model.py",
    "vllm/models/deepseek_v41/nvidia/ops/mhc.py",
    "vllm/models/deepseek_v41/nvidia/pipeline.py",
    "vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/columns.py",
    "vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/indexer_metadata.py",
    "vllm/parser/deepseek_v4.py",
    "vllm/parser/deepseek_v41.py",
    "vllm/parser/engine/events.py",
    "vllm/parser/engine/parser_engine.py",
    "vllm/parser/engine/parser_engine_config.py",
    "vllm/parser/engine/streaming_parser_engine.py",
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/worker/gpu/spec_decode/dspark/utils.py",
]


def test_all_overlay_files_compile_cleanly():
    import vllm

    pkg_root = Path(vllm.__file__).resolve().parent.parent
    for rel in OVERLAY_FILES:
        fp = pkg_root / rel
        assert fp.is_file(), f"Missing mounted overlay file: {fp}"
        py_compile.compile(str(fp), doraise=True)


def test_envs_registered_without_unknown_warnings(monkeypatch):
    import vllm.envs as envs

    expected = [
        "VLLM_DSV41_PCIE_P2P",
        "VLLM_DSV41_ENGRAM_STREAM_LOAD",
        "VLLM_DSV41_ENGRAM_GPU_LAYERS",
        "VLLM_DSV41_SPREAD_DECODE",
        "VLLM_DSV41_SPREAD_ADAPTIVE",
        "VLLM_DSV41_MIXED_PREFILL_TOKENS",
    ]
    for name in expected:
        assert name in envs.environment_variables, f"{name} not registered in vllm.envs"

    monkeypatch.setenv("VLLM_DSV41_PCIE_P2P", "1")
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_STREAM_LOAD", "1")
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_GPU_LAYERS", "1")
    monkeypatch.setenv("VLLM_DSV41_SPREAD_DECODE", "8")
    monkeypatch.setenv("VLLM_DSV41_SPREAD_ADAPTIVE", "1")
    monkeypatch.setenv("VLLM_DSV41_MIXED_PREFILL_TOKENS", "512")

    assert envs.VLLM_DSV41_PCIE_P2P is True
    assert envs.VLLM_DSV41_ENGRAM_STREAM_LOAD is True
    assert envs.VLLM_DSV41_ENGRAM_GPU_LAYERS == "1"
    assert envs.VLLM_DSV41_SPREAD_DECODE == "8"
    assert envs.VLLM_DSV41_SPREAD_ADAPTIVE is True
    assert envs.VLLM_DSV41_MIXED_PREFILL_TOKENS == 512


def test_cute_dsl_arch_skips_gpu0_probe(monkeypatch):
    import cutlass.base_dsl.env_manager as em

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_80")
    called = False

    def _boom(_prefix):
        nonlocal called
        called = True
        raise AssertionError("detect_gpu_arch should not be called when CUTE_DSL_ARCH=sm_80")

    monkeypatch.setattr(em, "detect_gpu_arch", _boom)
    mgr = em.EnvironmentVarManager("CUTE_DSL")
    assert mgr.arch == "sm_80"
    assert not called


def test_patch0001_pcie_p2p_opt_in_guards(monkeypatch):
    from vllm.models.deepseek_v41.nvidia.ops import mhc
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import columns

    fake_comm = SimpleNamespace(disabled=True, fully_connected=False)
    fake_group = SimpleNamespace(
        world_size=4,
        device=torch.device("cuda", 0),
        cpu_group=object(),
        device_communicator=SimpleNamespace(ca_comm=fake_comm),
    )
    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4, enable_expert_parallel=False
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(hidden_size=5120)),
    )

    monkeypatch.setattr(mhc.current_platform, "is_device_capability", lambda cap: cap == 80)
    monkeypatch.setattr(columns.current_platform, "is_device_capability", lambda cap: cap == 80)
    monkeypatch.setattr(mhc, "get_tp_group", lambda: fake_group)
    monkeypatch.setattr(columns, "get_tp_group", lambda: fake_group)

    # Default (VLLM_DSV41_PCIE_P2P=0): disabled because ca_comm.fully_connected=False
    monkeypatch.setenv("VLLM_DSV41_PCIE_P2P", "0")
    assert mhc.supports_ampere_all_reduce(fake_cfg) is False
    assert columns.supports_column_gathers(fake_cfg) is False

    # Opt-in (VLLM_DSV41_PCIE_P2P=1) with mocked peer-accessible 4-GPU group
    monkeypatch.setenv("VLLM_DSV41_PCIE_P2P", "1")
    monkeypatch.setattr(mhc, "ampere_pcie_p2p_tp_ready", lambda: True)
    assert mhc.supports_ampere_all_reduce(fake_cfg) is True
    assert columns.supports_column_gathers(fake_cfg) is True

    # Expert parallel still rejected for AmpereAllReduce
    fake_cfg.parallel_config.enable_expert_parallel = True
    assert mhc.supports_ampere_all_reduce(fake_cfg) is False


def test_patch0002_engram_zero_transient_streaming_and_skip(tmp_path: Path):
    from safetensors.torch import save_file

    from vllm.model_executor.model_loader.weight_utils import (
        clear_skip_weight_names,
        register_skip_weight_names,
        safetensors_weights_iterator,
    )
    from vllm.models.deepseek_v41.common.engram import (
        ParallelEngramEmbedding,
        _locate_safetensors_tensor,
    )

    # Build a tiny real sharded safetensors checkpoint with an Engram shard
    num_rows, dim, block = 64, 64, 32
    scale_dim = dim // block
    w_bytes = torch.arange(num_rows * dim, dtype=torch.int64).remainder(251).to(torch.uint8)
    w_fp8 = w_bytes.view(num_rows, dim).view(torch.float8_e4m3fn)
    s_u8 = torch.arange(num_rows * scale_dim, dtype=torch.int64).remainder(127).to(torch.uint8).view(num_rows, scale_dim)
    other = torch.ones((4, 4), dtype=torch.bfloat16)

    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"other.weight": other}, str(shard1))
    save_file(
        {
            "layers.1.engram.embed.weight": w_fp8,
            "layers.1.engram.embed.scale": s_u8,
        },
        str(shard2),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "other.weight": shard1.name,
                    "layers.1.engram.embed.weight": shard2.name,
                    "layers.1.engram.embed.scale": shard2.name,
                }
            }
        )
    )

    # 1. Verify skip registry filters Engram weights in safetensors_weights_iterator
    register_skip_weight_names(
        ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale")
    )
    try:
        yielded = [
            name
            for name, _ in safetensors_weights_iterator(
                [str(shard1), str(shard2)], use_tqdm_on_load=False
            )
        ]
        assert yielded == ["other.weight"]
    finally:
        clear_skip_weight_names()

    # 2. Verify _locate_safetensors_tensor + chunked fill_from_checkpoint byte-exact
    path, base = _locate_safetensors_tensor(
        str(tmp_path), "layers.1.engram.embed.weight", (num_rows, dim), ("F8_E4M3", "U8")
    )
    assert Path(path) == shard2
    assert base > 8

    # Construct a minimal stub ParallelEngramEmbedding representing rank 2 of 4 (rows 32..48)
    stub = ParallelEngramEmbedding.__new__(ParallelEngramEmbedding)
    torch.nn.Module.__init__(stub)
    stub.packed_fp4 = False
    stub.num_embeddings = num_rows
    stub.dim = dim
    stub.block_size = block
    stub.row_bytes = dim
    stub.vocab_start_idx = 32
    stub.part_num_embeddings = 16
    stub.weight = torch.nn.Parameter(
        torch.zeros((16, dim), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    stub.weight_scale_inv = torch.nn.Parameter(
        torch.zeros((16, scale_dim), dtype=torch.uint8), requires_grad=False
    )
    stub._stream_fill = (str(tmp_path), "layers.1.engram")

    # Small chunk_bytes=128 exercises multi-chunk preadv boundaries
    stub.fill_from_checkpoint(threads=2, chunk_bytes=128)
    assert not stub.needs_checkpoint_fill
    assert torch.equal(
        stub.weight.data.view(torch.uint8), w_fp8[32:48].view(torch.uint8)
    )
    assert torch.equal(stub.weight_scale_inv.data, s_u8[32:48])


def test_patch0003_dspark_pp2_aux_flag_and_tp_embed_loader(tmp_path: Path):
    from safetensors.torch import save_file

    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model
    from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
        _load_checkpoint_embed_into_draft,
    )

    assert DeepseekV4Model.supports_aux_hidden_states_over_pp is True

    # Build a synthetic checkpoint with embed.weight [32, 16] and verify TP-sharded weight_loader
    full_embed = torch.arange(32 * 16, dtype=torch.bfloat16).view(32, 16)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"embed.weight": full_embed}, str(shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": shard.name}})
    )

    # Simulate TP rank 1 of 4 (rows 8..16)
    draft_embed = torch.nn.Module()
    draft_embed.weight = torch.nn.Parameter(
        torch.zeros((8, 16), dtype=torch.bfloat16), requires_grad=False
    )

    def fake_tp_loader(param, loaded):
        param.data.copy_(loaded[8:16])

    draft_embed.weight.weight_loader = fake_tp_loader
    fake_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model_weights=str(tmp_path), model=str(tmp_path))
    )
    _load_checkpoint_embed_into_draft(fake_vllm_cfg, draft_embed)
    assert torch.equal(draft_embed.weight.data, full_embed[8:16])


def test_patch0004_scheduler_adaptive_spread_and_mixed_prefill(monkeypatch):
    from vllm.v1.core.sched.scheduler import Scheduler, _spread_decode_slots

    # Verify _spread_decode_slots parsing
    monkeypatch.setenv("VLLM_DSV41_SPREAD_DECODE", "auto")
    assert _spread_decode_slots() == 8
    monkeypatch.setenv("VLLM_DSV41_SPREAD_DECODE", "8")
    assert _spread_decode_slots() == 8
    monkeypatch.setenv("VLLM_DSV41_SPREAD_DECODE", "0")
    assert _spread_decode_slots() == 0

    def make_req(rid: str, *, decode: bool = True, out_tokens: int = 5):
        return SimpleNamespace(
            request_id=rid,
            is_prefill_chunk=not decode,
            num_computed_tokens=16 if decode else 4,
            num_prompt_tokens=16,
            num_output_tokens=out_tokens if decode else 0,
            mm_features=[],
        )

    def make_sched(pp_size: int, slots: int, adaptive: bool):
        s = Scheduler.__new__(Scheduler)
        s.parallel_config = SimpleNamespace(pipeline_parallel_size=pp_size)
        s.spread_decode_slots = slots
        s.spread_decode_adaptive = adaptive
        s._spread_admitted = 0
        s._spread_step_cap = 0
        s._spread_last = {}
        s.current_step = 0
        s.running = []
        return s

    # Case 1: C=1 at PP=2 -> untouched (cap=0)
    s = make_sched(pp_size=2, slots=8, adaptive=True)
    s.running = [make_req("r0")]
    s._prepare_spread_decode()
    assert s._spread_step_cap == 0

    # Case 2: C=8 at PP=2, slots=8, adaptive=True -> cap=4 (fixes 50% PP bubble!)
    s = make_sched(pp_size=2, slots=8, adaptive=True)
    s.running = [make_req(f"r{i}") for i in range(8)]
    s._prepare_spread_decode()
    assert s._spread_step_cap == 4

    # Case 3: C=8 at PP=2, slots=8, adaptive=False -> cap=0 (legacy fixed behavior)
    s_fixed = make_sched(pp_size=2, slots=8, adaptive=False)
    s_fixed.running = [make_req(f"r{i}") for i in range(8)]
    s_fixed._prepare_spread_decode()
    assert s_fixed._spread_step_cap == 0

    # Case 4: C=20 with late arrivals -> fair LRU rotation, zero starvation
    s = make_sched(pp_size=2, slots=4, adaptive=True)
    early = [make_req(f"early{i}") for i in range(4)]
    s.running = list(early)
    for step in range(1, 6):
        s.current_step = step
        s._prepare_spread_decode()
        for r in s.running[: s._spread_step_cap or len(s.running)]:
            s._spread_last[r.request_id] = step
    late = [make_req(f"late{i}") for i in range(16)]
    s.running.extend(late)
    served = {r.request_id: [] for r in s.running}
    for step in range(6, 46):
        s.current_step = step
        s._prepare_spread_decode()
        assert s._spread_step_cap == 4
        picked = [r for r in s.running if s._is_spread_decode(r)][: s._spread_step_cap]
        for r in picked:
            s._spread_last[r.request_id] = step
            served[r.request_id].append(step)
    counts = {k: len(v) for k, v in served.items()}
    assert min(counts.values()) >= 7, counts
    assert max(counts.values()) <= 9, counts
    for rid, steps in served.items():
        gaps = [b - a for a, b in zip(steps, steps[1:])]
        assert max(gaps) <= 5, (rid, gaps)


def test_patch0005_sm80_pp_relay_and_adaptive_verify(monkeypatch):
    from vllm.models.deepseek_v41.nvidia.pipeline import PipelineBoundary, PipelineRelay
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        indexer as amp_idx,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        indexer_metadata as amp_meta,
    )
    from vllm.models.deepseek_v41 import attention as dsv41_attn
    from vllm.models.deepseek_v41.nvidia.specialized_decode import ampere

    # Adaptive verification backend capability
    assert amp_meta.AmpereIndexerBackend.supports_device_cpu_query_lens_mismatch() is True

    # PipelineRelay on SM80 chooses 68 B MXFP4 + AmpereIndexerCache
    monkeypatch.setattr(dsv41_attn.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(ampere, "is_ampere", lambda: True)
    monkeypatch.setattr(ampere, "indexer_uses_fp4", lambda _cfg: True)

    fake_vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                index_head_dim=128,
                compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
            )
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(block_size=128),
        attention_config=SimpleNamespace(
            resolve_indexer_kv_dtype=lambda default: "mxfp4"
        ),
    )

    # Stub DeepseekV4IndexerCache.__init__ so it doesn't touch CUDA/forward_context
    def _stub_init(self, *, head_dim, dtype, prefix, cache_config, compress_ratio):
        torch.nn.Module.__init__(self)
        self.head_dim = head_dim
        self.dtype = dtype
        self.prefix = prefix
        self.compress_ratio = compress_ratio

    monkeypatch.setattr(dsv41_attn.DeepseekV4IndexerCache, "__init__", _stub_init)
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.nvidia.pipeline.PipelineCache.__init__",
        lambda self, cfg, prefix: torch.nn.Module.__init__(self),
    )

    relay = PipelineRelay(
        fake_vllm_cfg,
        "model",
        incoming=PipelineBoundary(kv_source=20, index_source=20, candidate_source=20, indexer_k_source=20),
        outgoing=PipelineBoundary(),
    )
    assert relay.index_row_bytes == 68
    assert isinstance(relay.index_cache, amp_idx.AmpereIndexerCache)


def test_patch0006_pp2_decoder_replay_at_stage_start(monkeypatch):
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    # Verify write_kv dispatches to mhc_pre (not mhc_shifted_post_pre) when residual is None
    called = {}

    def fake_mhc_pre(x, *args, **kwargs):
        called["mhc_pre"] = x
        return None, None, x * 2, None

    def fail_shifted(*args, **kwargs):
        raise AssertionError("mhc_shifted_post_pre must not run when residual is None")

    monkeypatch.setattr(dsv41_model, "mhc_pre_delayed_ampere", fake_mhc_pre)
    monkeypatch.setattr(dsv41_model, "mhc_shifted_post_pre", fail_shifted)

    layer = dsv41_model.DeepseekV4DecoderLayer.__new__(dsv41_model.DeepseekV4DecoderLayer)
    layer.engram = None
    layer.use_sequence_parallel = False
    layer.ampere_mhc = True
    layer.hc_attn_fn = None
    layer.hc_attn_scale = None
    layer.hc_attn_base = None
    layer.rms_norm_eps = 1e-20
    layer.hc_eps = 1e-6
    layer.hc_post_alpha = 2.0
    layer.hc_sinkhorn_iters = 20
    layer.attn_norm = SimpleNamespace(weight=None, variance_epsilon=1e-20)
    layer.fuse_mhc_all_reduce = False
    layer.hc_attn_boundary_weight = None
    layer.attn = SimpleNamespace(
        forward_kv=lambda pos, x: called.setdefault("forward_kv", (pos, x))
    )

    x = torch.ones((4, 4, 8), dtype=torch.bfloat16)
    pos = torch.arange(4)
    pre_mix = torch.ones((4, 4), dtype=torch.bfloat16)
    layer.write_kv(x, pos, None, pre_mix, None, None, None)
    assert "mhc_pre" in called
    assert torch.equal(called["forward_kv"][1], x * 2)

