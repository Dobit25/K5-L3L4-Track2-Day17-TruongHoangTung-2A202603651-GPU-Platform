"""Bonus: torch.distributed (gloo backend on CPU) all-reduce vs ring formula 2*(N-1)/N * S / B."""
from __future__ import annotations

import json
import multiprocessing as mp
import socket
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "bonus" / "gloo_allreduce.json"
SIZES_MB = [4, 16, 64]
ITERS = 8
WARMUP = 3


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, world_size: int, port: int, q) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    results = {}
    for mb in SIZES_MB:
        numel = (mb * 1024 * 1024) // 4  # float32 = 4 bytes
        tensor = torch.ones(numel, dtype=torch.float32)
        for _ in range(WARMUP):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        dist.barrier()
        times_ms = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        results[mb] = statistics.median(times_ms)
    if rank == 0:
        q.put(results)
    dist.destroy_process_group()


def _bench_world(world_size: int) -> dict[int, float]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, world_size, port, q)) for r in range(world_size)]
    for p in procs:
        p.start()
    res = q.get(timeout=120)
    for p in procs:
        p.join(timeout=30)
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")
    return res


def main() -> None:
    measured = {}
    for n in [2, 4]:
        measured[n] = _bench_world(n)

    # Estimate baseline effective ring bandwidth B (MB/s) from N=2 largest tensor (64 MB):
    # Ring traffic per rank = 2 * (N - 1) / N * S. For N=2, S=64 MB => traffic = 64 MB.
    ref_mb = max(SIZES_MB)
    ref_t_s = measured[2][ref_mb] / 1000.0
    eff_bw_mb_s = (2.0 * (2 - 1) / 2.0 * ref_mb) / ref_t_s

    rows = []
    for n in [2, 4]:
        ring_factor = 2.0 * (n - 1) / n
        for mb in SIZES_MB:
            meas_ms = measured[n][mb]
            pred_ms = (ring_factor * mb / eff_bw_mb_s) * 1000.0
            rows.append({
                "world_size": n,
                "size_mb": mb,
                "ring_factor": ring_factor,
                "measured_median_ms": round(meas_ms, 3),
                "ring_predicted_ms": round(pred_ms, 3),
                "ratio_meas_to_pred": round(meas_ms / pred_ms, 3),
            })

    out = {
        "backend": "gloo",
        "device": "cpu",
        "baseline_bw_mb_s_from_n2_64mb": round(eff_bw_mb_s, 2),
        "rows": rows,
        "time": time.time(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

