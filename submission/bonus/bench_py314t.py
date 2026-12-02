"""Bonus: Compare pure-Python W1 threads across GIL-enabled Python vs Python 3.14t free-threaded."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.s2.workloads import w1_route_cost  # noqa: E402

TASKS = [(i + 1,) for i in range(16)]
NS = [1, 2, 4, 8]


def _bench_single() -> dict:
    t0 = time.perf_counter()
    _ = [w1_route_cost(*t) for t in TASKS]
    seq_s = time.perf_counter() - t0

    threads = {}
    for n in NS:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            _ = list(ex.map(lambda t: w1_route_cost(*t), TASKS))
        dt = time.perf_counter() - t0
        threads[str(n)] = {"seconds": round(dt, 4), "speedup": round(seq_s / dt, 3)}

    gil_fn = getattr(sys, "_is_gil_enabled", None)
    return {
        "python": sys.version.split()[0],
        "version_full": sys.version.splitlines()[0],
        "gil_enabled": gil_fn() if gil_fn is not None else True,
        "sequential_s": round(seq_s, 4),
        "threads": threads,
    }


def main() -> None:
    if "--single" in sys.argv:
        print(json.dumps(_bench_single()))
        return

    import subprocess

    py312 = ROOT / ".venv" / "Scripts" / "python.exe"
    py314t = ROOT / "data" / ".venv314t" / "Scripts" / "python.exe"
    runs = {}
    for label, exe in [("python_312_gil", py312), ("python_314t_nogil", py314t)]:
        if not exe.exists():
            raise FileNotFoundError(f"Missing interpreter: {exe}")
        res = subprocess.run([str(exe), __file__, "--single"], cwd=ROOT, capture_output=True, text=True, check=True)
        runs[label] = json.loads(res.stdout.strip().splitlines()[-1])

    out = {"workload": "w1_route_cost (16 tasks)", "ns": NS, "runs": runs, "time": time.time()}
    out_path = ROOT / "results" / "bonus" / "py314t_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

