"""Optional GPU stress check for upstream PR #66497 SM80 CuTe collectives over
PCIe Gen4 x16 BAR1 P2P.

RUN ONLY WHEN SERVING IS STOPPED (extra CUDA/NCCL contexts do not fit alongside
the running 8-GPU vLLM server).

Example (TP4 switch-local group 0,1,2,3):
  docker run --rm --runtime=nvidia --shm-size=8g \
    -e NVIDIA_VISIBLE_DEVICES=0,1,2,3 \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUTE_DSL_ARCH=sm_80 \
    -e NCCL_P2P_LEVEL=SYS \
    -v "$(pwd)/tests:/tests:ro" \
    --entrypoint /usr/local/bin/torchrun \
    vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c \
    --standalone --nproc_per_node=4 /tests/verify_pcie_p2p_stress.py --replays 10000
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replays", type=int, default=10000)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)

    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_gather import (
        AmpereAllGather,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import (
        AmpereAllReduce,
    )

    group = dist.group.WORLD
    ar = AmpereAllReduce(group, args.hidden, device, top_k=6)
    cols = 32320 // (world_size // 4) if world_size >= 4 else 32320
    ag = AmpereAllGather(group, cols * 2, 128, device, side_by_side=True)

    # Warmup + content verification
    expected_sum = float(world_size * (world_size + 1) // 2)
    x = torch.full((args.rows, args.hidden), float(local_rank + 1), dtype=torch.bfloat16, device=device)
    out = ar(x)
    assert torch.equal(out, torch.full_like(out, expected_sum)), "AmpereAllReduce mismatch!"

    gx = torch.full((args.rows, cols), float(local_rank + 1), dtype=torch.bfloat16, device=device)
    gout = ag.gather_columns(gx)
    assert gout is not None
    for r in range(world_size):
        assert torch.equal(
            gout[:, r * cols : (r + 1) * cols],
            torch.full((args.rows, cols), float(r + 1), dtype=torch.bfloat16, device=device),
        ), f"AmpereAllGather mismatch on slice {r}!"

    # Timed CUDA-graph replay loop
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ar_out = ar(x)
        ag_out = ag.gather_columns(gx)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(args.replays):
        val = float(((local_rank + i) % 7) + 1)
        x.fill_(val)
        gx.fill_(val)
        g.replay()
        if i % 1000 == 0 or i == args.replays - 1:
            torch.cuda.synchronize()
            exp = sum(float(((r + i) % 7) + 1) for r in range(world_size))
            assert torch.equal(ar_out, torch.full_like(ar_out, exp)), f"AR fail at iter {i}"
            for r in range(world_size):
                exp_r = float(((r + i) % 7) + 1)
                assert torch.equal(
                    ag_out[:, r * cols : (r + 1) * cols],
                    torch.full((args.rows, cols), exp_r, dtype=torch.bfloat16, device=device),
                ), f"AG fail at iter {i} rank {r}"
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1e6 / args.replays
    if local_rank == 0:
        print(
            f"PASS: world={world_size} rows={args.rows} replays={args.replays} "
            f"combined AR+AG avg={dt:.2f} us/iter"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
