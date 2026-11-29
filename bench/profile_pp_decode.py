#!/usr/bin/env python3
"""Capture and analyze a bounded PP=2 decode PyTorch trace on dsv41.

Designed to diagnose PP0 vs PP1 pipeline serialization on TP4/PP2 without
external Python dependencies (stdlib only).

Usage:
  # 1. Start the server once with profiling enabled:
  #      ./run.sh --profile
  #
  # 2. Capture one bounded 6-iteration decode window at C=2 (or C=16):
  #      python3 bench/profile_pp_decode.py --concurrency 2
  #      python3 bench/profile_pp_decode.py --concurrency 16 --profile-dir ~/dsv41-prof
  #
  # 3. Or analyze existing traces offline (no server needed):
  #      python3 bench/profile_pp_decode.py --analyze-only ~/dsv41-prof/*.json.gz
  #
  # NOTE: Capture at most ONE profiling window per profiled server process
  # (libkineto can crash on a second session destructor), then relaunch with
  # plain `./run.sh` for normal serving.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
RANK_PP_TP_RE = re.compile(r"pp(\d+)_tp(\d+)", re.IGNORECASE)
RANK_NUM_RE = re.compile(r"(?:^|[_-])rank[_-]?(\d+)(?:[_.-]|$)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# ---------------------------------------------------------------------------

def _parse_base(base_url: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return host, port, prefix


def _http_post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, str]:
    host, port, prefix = _parse_base(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {}
        body = b""
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        conn.request("POST", f"{prefix}{path}", body=body, headers=headers)
        resp = conn.getresponse()
        text = resp.read().decode("utf-8", "replace")
        return resp.status, text
    finally:
        conn.close()


def _http_get(base_url: str, path: str, timeout: float = 15.0) -> tuple[int, str]:
    host, port, prefix = _parse_base(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", f"{prefix}{path}")
        resp = conn.getresponse()
        text = resp.read().decode("utf-8", "replace")
        return resp.status, text
    finally:
        conn.close()


def _stream_decode_worker(
    base_url: str,
    model: str,
    req_idx: int,
    max_tokens: int,
    warmup_tokens: int,
    ready_event: threading.Event,
    stop_event: threading.Event,
) -> dict[str, Any]:
    """Stream one short-context decode request and record inter-token gaps."""
    host, port, prefix = _parse_base(base_url)
    prompt = (
        f"[probe-{req_idx}-{int(time.time())}] "
        "Write a continuous numbered list of short observations about distributed "
        "GPU pipelines, starting at 1 and continuing without stopping."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=300.0)
    token_times: list[float] = []
    t0 = time.perf_counter()
    try:
        conn.request(
            "POST",
            f"{prefix}/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", "replace")
            raise RuntimeError(f"req {req_idx}: HTTP {resp.status}: {err[:300]}")

        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                token_times.append(time.perf_counter())
                if len(token_times) >= warmup_tokens and not ready_event.is_set():
                    ready_event.set()
            if stop_event.is_set() and len(token_times) >= warmup_tokens + 20:
                break
    finally:
        conn.close()

    gaps_ms = [
        (token_times[i] - token_times[i - 1]) * 1e3
        for i in range(1, len(token_times))
    ]
    return {
        "req_idx": req_idx,
        "tokens": len(token_times),
        "ttft_ms": (token_times[0] - t0) * 1e3 if token_times else None,
        "median_gap_ms": sorted(gaps_ms)[len(gaps_ms) // 2] if gaps_ms else None,
    }


def capture_traces(args: argparse.Namespace) -> list[str]:
    status, body = _http_get(args.base, "/v1/models")
    if status != 200:
        raise RuntimeError(f"Server at {args.base} not healthy: HTTP {status}: {body[:200]}")

    prof_dir = Path(os.path.expanduser(args.profile_dir))
    prof_dir.mkdir(parents=True, exist_ok=True)
    before = set(prof_dir.glob("*.json*"))

    prefix = args.prefix or f"pp_decode_c{args.concurrency}_{time.strftime('%H%M%S')}"
    ready_events = [threading.Event() for _ in range(args.concurrency)]
    stop_event = threading.Event()

    print(
        f"[capture] launching C={args.concurrency} decode streams against {args.base} "
        f"(model={args.model}, warmup={args.warmup_tokens} tok, max_iters={args.max_iters})",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                _stream_decode_worker,
                args.base,
                args.model,
                i,
                args.max_tokens,
                args.warmup_tokens,
                ready_events[i],
                stop_event,
            )
            for i in range(args.concurrency)
        ]

        deadline = time.monotonic() + 180.0
        for i, ev in enumerate(ready_events):
            remaining = max(0.1, deadline - time.monotonic())
            if not ev.wait(timeout=remaining):
                stop_event.set()
                raise RuntimeError(f"Request {i} did not reach warmup within 180s")

        if any(f.done() for f in futures):
            stop_event.set()
            for f in futures:
                if f.done():
                    f.result()
            raise RuntimeError("A request ended before the profiling window started")

        print(f"[capture] all {args.concurrency} streams decoding; POST /start_profile (prefix={prefix})", flush=True)
        start_payload: dict[str, Any] = {
            "profile_prefix": prefix,
            "max_iterations": args.max_iters,
        }
        if args.delay_iters > 0:
            start_payload["delay_iterations"] = args.delay_iters
        st, resp_txt = _http_post_json(args.base, "/start_profile", start_payload)
        if st == 404:
            stop_event.set()
            raise RuntimeError(
                "POST /start_profile returned 404. Relaunch the server with "
                "`./run.sh --profile` first."
            )
        if st != 200:
            stop_event.set()
            raise RuntimeError(f"POST /start_profile failed: HTTP {st}: {resp_txt[:300]}")

        try:
            time.sleep(args.window_secs)
        finally:
            print("[capture] POST /stop_profile", flush=True)
            st2, resp2 = _http_post_json(args.base, "/stop_profile")
            if st2 != 200:
                print(f"[capture] warning: /stop_profile HTTP {st2}: {resp2[:200]}", file=sys.stderr)
            stop_event.set()

        results = [f.result() for f in futures]

    meds = [r["median_gap_ms"] for r in results if r["median_gap_ms"] is not None]
    if meds:
        print(
            f"[capture] client streams done: {len(results)} reqs, "
            f"tokens={[r['tokens'] for r in results]}, "
            f"median_gap_ms={[round(m, 2) for m in meds]}",
            flush=True,
        )

    # Wait for trace files to appear and stabilize in size.
    print(f"[capture] waiting for trace files in {prof_dir} ...", flush=True)
    t_wait = time.monotonic()
    prev_sizes: dict[Path, int] = {}
    stable_ticks = 0
    found: list[Path] = []
    while time.monotonic() - t_wait < args.flush_timeout:
        candidates = sorted(
            p for p in prof_dir.glob("*.json*")
            if p not in before or prefix in p.name
        )
        # Prefer files matching prefix if present
        prefixed = [p for p in candidates if prefix in p.name]
        active = prefixed or candidates
        if active:
            cur_sizes = {p: p.stat().st_size for p in active if p.exists()}
            if cur_sizes and cur_sizes == prev_sizes and all(sz > 0 for sz in cur_sizes.values()):
                stable_ticks += 1
                if stable_ticks >= 2:
                    found = sorted(cur_sizes.keys())
                    break
            else:
                stable_ticks = 0
                prev_sizes = cur_sizes
        time.sleep(1.0)

    if not found:
        raise RuntimeError(
            f"No trace files appeared in {prof_dir} within {args.flush_timeout}s."
        )
    print(f"[capture] found {len(found)} trace file(s):", flush=True)
    for p in found:
        print(f"  - {p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return [str(p) for p in found]


# ---------------------------------------------------------------------------
# Trace loading & PP0 vs PP1 overlap analysis
# ---------------------------------------------------------------------------

def _decompress_text(path: str) -> str:
    if path.endswith(".gz"):
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        chunks: list[bytes] = []
        with open(path, "rb") as f:
            while True:
                buf = f.read(1 << 20)
                if not buf:
                    break
                try:
                    chunks.append(d.decompress(buf))
                except zlib.error:
                    break
        return b"".join(chunks).decode("utf-8", "replace")
    with open(path, "rb") as f:
        return f.read().decode("utf-8", "replace")


def load_gpu_events(path: str) -> tuple[list[dict[str, Any]], bool]:
    """Load GPU kernel/memcpy/memset events from a chrome trace (.json or .json.gz)."""
    text = _decompress_text(path)
    truncated = False
    try:
        trace = json.loads(text)
        events = trace.get("traceEvents", trace) if isinstance(trace, dict) else trace
    except json.JSONDecodeError:
        truncated = True
        idx = text.find('"traceEvents"')
        if idx < 0:
            return [], True
        idx = text.find("[", idx)
        if idx < 0:
            return [], True
        idx += 1
        dec = json.JSONDecoder()
        events = []
        n = len(text)
        while idx < n:
            while idx < n and text[idx] in " \t\r\n,":
                idx += 1
            if idx >= n or text[idx] == "]":
                break
            try:
                obj, idx = dec.raw_decode(text, idx)
            except Exception:
                break
            events.append(obj)

    gpu_events = [
        e for e in events
        if isinstance(e, dict)
        and e.get("ph") == "X"
        and e.get("cat") in GPU_CATS
        and (e.get("dur") or 0) > 0
        and e.get("ts") is not None
    ]
    gpu_events.sort(key=lambda e: (e["ts"], e["ts"] + e["dur"]))
    return gpu_events, truncated


def parse_stage_rank(path: str) -> tuple[int | None, int | None]:
    """Return (pp_stage, tp_rank) if inferable from filename."""
    name = os.path.basename(path)
    m = RANK_PP_TP_RE.search(name)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = RANK_NUM_RE.search(name)
    if m2:
        r = int(m2.group(1))
        return r // 4, r % 4
    return None, None


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        ls, le = merged[-1]
        if s <= le:
            if e > le:
                merged[-1] = (ls, e)
        else:
            merged.append((s, e))
    return merged


def intersect_intervals(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def clip_intervals(
    ivs: list[tuple[float, float]], lo: float, hi: float
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in ivs:
        cs = max(s, lo)
        ce = min(e, hi)
        if ce > cs:
            out.append((cs, ce))
    return out


def sum_len(ivs: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in ivs)


def classify_bucket(name: str) -> str | None:
    low = name.lower()
    if "nccldevkernel_broadcast" in low or "ncclkernel_broadcast" in low:
        return "nccl_broadcast"
    if "nccldevkernel_sendrecv" in low or "ncclkernel_sendrecv" in low:
        return "nccl_sendrecv"
    if "nccldevkernel" in low or "ncclkernel" in low:
        return "nccl_other"
    if "twoshot" in low or "allreduce" in low or "ampereallreduce" in low:
        return "cute_allreduce"
    if "lamport" in low or "allgather" in low:
        return "cute_allgather"
    if "marlin" in low:
        return "marlin_moe"
    if "mla" in low or "flash" in low or "sparse_attn" in low:
        return "mla_attn"
    if "engram" in low:
        return "engram"
    if "memcpy" in low:
        return "gpu_memcpy"
    if "mxfp8" in low or "gemv" in low or "gemm" in low or "cutlass" in low or "cute" in low:
        return "gemm_cute"
    return None


def summarize_rank(
    path: str,
    gpu_events: list[dict[str, Any]],
    truncated: bool,
    top_n: int,
    gap_us: float,
) -> dict[str, Any]:
    name = os.path.basename(path)
    pp, tp = parse_stage_rank(path)
    print(f"\n== {name} (pp={pp}, tp={tp})")
    if not gpu_events:
        print(
            "   no GPU events"
            + (" (TRUNCATED export)" if truncated else " (frontend/CPU-only trace)")
        )
        return {"path": path, "name": name, "pp": pp, "tp": tp, "events": []}

    raw_ivs = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in gpu_events]
    merged = merge_intervals(raw_ivs)
    t_start = merged[0][0]
    t_end = merged[-1][1]
    span = t_end - t_start
    busy = sum_len(merged)

    # Identify idle gaps >= gap_us along with surrounding kernels
    gaps: list[tuple[float, float, str, str]] = []
    last_end = raw_ivs[0][1]
    last_name = gpu_events[0]["name"]
    for ev, (s, e) in zip(gpu_events[1:], raw_ivs[1:]):
        if s > last_end and (s - last_end) >= gap_us:
            gaps.append((s - last_end, last_end, last_name, ev["name"]))
        if e >= last_end:
            last_end = e
            last_name = ev["name"]

    # Stream breakdown + intra-rank stream overlap
    by_stream: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    stream_counts: dict[str, int] = collections.Counter()
    by_kernel: dict[str, list[Any]] = collections.defaultdict(lambda: [0.0, 0, collections.Counter()])
    buckets: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])

    for e in gpu_events:
        args = e.get("args") or {}
        stream = str(args.get("stream", "?"))
        dur = float(e["dur"])
        ts = float(e["ts"])
        by_stream[stream].append((ts, ts + dur))
        stream_counts[stream] += 1
        rec = by_kernel[e["name"]]
        rec[0] += dur
        rec[1] += 1
        rec[2][stream] += 1
        b = classify_bucket(e["name"])
        if b:
            buckets[b][0] += dur
            buckets[b][1] += 1

    print(
        f"   span {span/1e3:.2f} ms | GPU-busy {busy/1e3:.2f} ms ({100*busy/span:.1f}%) | "
        f"kernels {len(gpu_events)} | gaps>={gap_us:.0f}us: {len(gaps)} "
        f"({sum(g[0] for g in gaps)/1e3:.2f} ms)"
    )

    # Per-stream summary
    stream_merged = {s: merge_intervals(ivs) for s, ivs in by_stream.items()}
    stream_parts = [
        f"s{s}={sum_len(ivs)/1e3:.2f}ms({stream_counts[s]}x)"
        for s, ivs in sorted(stream_merged.items(), key=lambda kv: -sum_len(kv[1]))
    ]
    print(f"   streams: {', '.join(stream_parts)}")
    if len(stream_merged) >= 2:
        ranked_s = sorted(stream_merged.items(), key=lambda kv: -sum_len(kv[1]))
        main_s, main_ivs = ranked_s[0]
        for other_s, other_ivs in ranked_s[1:4]:
            ov = sum_len(intersect_intervals(main_ivs, other_ivs))
            other_tot = sum_len(other_ivs)
            pct = (100.0 * ov / other_tot) if other_tot > 0 else 0.0
            print(
                f"   intra-rank overlap s{main_s} vs s{other_s}: "
                f"{ov/1e3:.2f} ms / {other_tot/1e3:.2f} ms ({pct:.1f}% of s{other_s} overlapped)"
            )

    if buckets:
        b_str = ", ".join(
            f"{k}={v[0]/1e3:.2f}ms({int(v[1])}x)"
            for k, v in sorted(buckets.items(), key=lambda kv: -kv[1][0])
        )
        print(f"   buckets: {b_str}")

    print("   top kernels:")
    for kname, (tot, cnt, s_ctr) in sorted(by_kernel.items(), key=lambda kv: -kv[1][0])[:top_n]:
        top_s = s_ctr.most_common(1)[0][0]
        print(
            f"     {tot/1e3:8.2f} ms  {cnt:5d}x  {tot/cnt:7.1f} us  [s{top_s:>3}]  {kname[:76]}"
        )

    if gaps:
        print("   largest idle gaps:")
        for dur, at, prev_k, next_k in sorted(gaps, reverse=True)[:5]:
            print(
                f"     {dur/1e3:8.2f} ms  @+{(at - t_start)/1e3:6.2f} ms  "
                f"{prev_k[:36]}  -->  {next_k[:36]}"
            )

    return {
        "path": path,
        "name": name,
        "pp": pp,
        "tp": tp,
        "events": gpu_events,
        "merged": merged,
        "t_start": t_start,
        "t_end": t_end,
        "span": span,
        "busy": busy,
        "gap_total": sum(g[0] for g in gaps),
    }


def analyze_pp_overlap(summaries: list[dict[str, Any]]) -> None:
    """Compare wall-clock GPU-active intervals between PP0 and PP1."""
    gpu_ranks = [s for s in summaries if s.get("events")]
    pp0 = [s for s in gpu_ranks if s["pp"] == 0]
    pp1 = [s for s in gpu_ranks if s["pp"] == 1]
    if not pp0 or not pp1:
        print("\n== PP0 vs PP1 overlap: skipped (need GPU traces from both pp=0 and pp=1)")
        return

    # Prefer matching tp=0 ranks (lowest tp in each stage)
    r0 = sorted(pp0, key=lambda s: (s["tp"] if s["tp"] is not None else 999, s["name"]))[0]
    r1 = sorted(pp1, key=lambda s: (s["tp"] if s["tp"] is not None else 999, s["name"]))[0]

    lo = max(r0["t_start"], r1["t_start"])
    hi = min(r0["t_end"], r1["t_end"])
    if hi <= lo:
        print(
            f"\n== PP0 vs PP1 overlap ({r0['name']} vs {r1['name']}): "
            f"NO shared timestamp window (PP0=[{r0['t_start']:.0f},{r0['t_end']:.0f}], "
            f"PP1=[{r1['t_start']:.0f},{r1['t_end']:.0f}])"
        )
        return

    iv0 = clip_intervals(r0["merged"], lo, hi)
    iv1 = clip_intervals(r1["merged"], lo, hi)
    both = intersect_intervals(iv0, iv1)
    union = merge_intervals(iv0 + iv1)

    win = hi - lo
    t0 = sum_len(iv0)
    t1 = sum_len(iv1)
    tb = sum_len(both)
    tu = sum_len(union)
    t0_only = t0 - tb
    t1_only = t1 - tb
    idle = win - tu
    overlap_of_min = (100.0 * tb / min(t0, t1)) if min(t0, t1) > 0 else 0.0

    print(f"\n== PP0 vs PP1 wall-clock overlap ({r0['name']} vs {r1['name']})")
    print(f"   shared window:   {win/1e3:8.2f} ms")
    print(f"   PP0 GPU busy:    {t0/1e3:8.2f} ms ({100*t0/win:5.1f}% of window)")
    print(f"   PP1 GPU busy:    {t1/1e3:8.2f} ms ({100*t1/win:5.1f}% of window)")
    print(f"   BOTH busy (#):   {tb/1e3:8.2f} ms ({100*tb/win:5.1f}% of window, {overlap_of_min:5.1f}% of min(PP0,PP1))")
    print(f"   PP0-only  (0):   {t0_only/1e3:8.2f} ms ({100*t0_only/win:5.1f}%)")
    print(f"   PP1-only  (1):   {t1_only/1e3:8.2f} ms ({100*t1_only/win:5.1f}%)")
    print(f"   BOTH idle (.):   {idle/1e3:8.2f} ms ({100*idle/win:5.1f}%)")

    # ASCII timeline over up to the first 40 ms of shared window (80 cols)
    slice_len = min(win, 40_000.0)
    cols = 80
    step = slice_len / cols
    bar = []
    for c in range(cols):
        cs = lo + c * step
        ce = cs + step
        b0 = sum_len(clip_intervals(iv0, cs, ce)) > 0.2 * step
        b1 = sum_len(clip_intervals(iv1, cs, ce)) > 0.2 * step
        bar.append("#" if (b0 and b1) else ("0" if b0 else ("1" if b1 else ".")))
    print(f"   timeline (first {slice_len/1e3:.1f} ms, {step/1e3:.2f} ms/col; #=both 0=PP0 1=PP1 .=idle):")
    print(f"   |{''.join(bar)}|")

    # Report NCCL events inside the shared window on PP0 and PP1
    for label, rec in (("PP0", r0), ("PP1", r1)):
        nccl_evs = [
            e for e in rec["events"]
            if lo <= e["ts"] <= hi
            and ("nccl" in e["name"].lower() or "broadcast" in e["name"].lower() or "sendrecv" in e["name"].lower())
        ]
        if nccl_evs:
            print(f"   {label} NCCL events in shared window (first 10 of {len(nccl_evs)}):")
            for e in nccl_evs[:10]:
                s = (e.get("args") or {}).get("stream", "?")
                print(
                    f"     @+{(e['ts'] - lo)/1e3:6.2f} ms  dur {e['dur']/1e3:6.2f} ms  "
                    f"[s{s:>3}]  {e['name'][:64]}"
                )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Capture and analyze a bounded PP=2 decode PyTorch trace on dsv41."
    )
    ap.add_argument("--base", default="http://127.0.0.1:8099", help="vLLM OpenAI API base URL")
    ap.add_argument("--model", default="dsv41", help="Served model name")
    ap.add_argument("--concurrency", type=int, default=2, help="Concurrent decode streams (default: 2)")
    ap.add_argument("--max-tokens", type=int, default=160, help="Max output tokens per stream")
    ap.add_argument("--warmup-tokens", type=int, default=8, help="Decoded tokens per stream before /start_profile")
    ap.add_argument("--max-iters", type=int, default=6, help="Worker iterations to profile (default: 6)")
    ap.add_argument("--delay-iters", type=int, default=0, help="Worker iterations to skip before recording")
    ap.add_argument("--window-secs", type=float, default=1.5, help="Seconds to wait before /stop_profile")
    ap.add_argument("--flush-timeout", type=float, default=60.0, help="Seconds to wait for trace files to flush")
    ap.add_argument("--profile-dir", default="~/dsv41-prof", help="Host trace directory mounted at /profiling")
    ap.add_argument("--prefix", default="", help="Optional trace filename prefix")
    ap.add_argument("--top", type=int, default=12, help="Top N kernels per rank")
    ap.add_argument("--gap-us", type=float, default=200.0, help="Idle gap threshold in microseconds")
    ap.add_argument(
        "--analyze-only",
        nargs="+",
        metavar="TRACE",
        help="Skip capture and analyze existing trace file(s) or glob(s)",
    )
    args = ap.parse_args()

    if args.analyze_only:
        paths: list[str] = []
        for pattern in args.analyze_only:
            expanded = glob.glob(os.path.expanduser(pattern))
            paths.extend(sorted(expanded) if expanded else [os.path.expanduser(pattern)])
    else:
        paths = capture_traces(args)

    summaries = []
    for p in paths:
        if not os.path.exists(p):
            print(f"missing: {p}", file=sys.stderr)
            continue
        gpu_events, truncated = load_gpu_events(p)
        summaries.append(summarize_rank(p, gpu_events, truncated, args.top, args.gap_us))

    if len(summaries) > 1:
        print("\n== per-rank summary")
        print(f"{'trace':<44} {'pp':>2} {'tp':>2} {'span ms':>8} {'busy ms':>8} {'gap ms':>8} {'kernels':>8}")
        for s in summaries:
            if not s.get("events"):
                continue
            pp_s = str(s["pp"]) if s["pp"] is not None else "?"
            tp_s = str(s["tp"]) if s["tp"] is not None else "?"
            print(
                f"{s['name'][:44]:<44} {pp_s:>2} {tp_s:>2} "
                f"{s['span']/1e3:>8.2f} {s['busy']/1e3:>8.2f} "
                f"{s['gap_total']/1e3:>8.2f} {len(s['events']):>8}"
            )
        analyze_pp_overlap(summaries)


if __name__ == "__main__":
    main()
