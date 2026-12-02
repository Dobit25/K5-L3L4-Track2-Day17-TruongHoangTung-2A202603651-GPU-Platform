"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue-, arrival-rate-, and cold-start-aware autoscaling policy."""
    cap = max(1e-6, obs.capacity)
    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    dt = max(1.0, obs.t - prev_t) if prev_t is not None else float(DECIDE_EVERY)

    # Estimate instantaneous arrival rate (tasks/s).
    if obs.waiting > 0:
        lam_now = obs.ready * cap + (obs.waiting - prev_w) / dt
    else:
        lam_now = float(obs.running)
    lam_now = max(0.0, lam_now)

    prev_lam = mem.get("lam_ema", lam_now)
    alpha = 0.65 if lam_now >= prev_lam else 0.35
    lam_ema = alpha * lam_now + (1.0 - alpha) * prev_lam

    # Smooth positive arrival growth rate to anticipate ramp before cold start finishes.
    raw_slope = max(0.0, (lam_now - prev_lam) / dt) if prev_t is not None else 0.0
    slope_ema = 0.5 * raw_slope + 0.5 * mem.get("slope_ema", 0.0)

    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting
    mem["lam_ema"] = lam_ema
    mem["slope_ema"] = slope_ema

    lookahead = min(obs.cold_s * 0.45, 16.0)
    projected_lam = lam_ema + slope_ema * lookahead

    drain_s = max(float(DECIDE_EVERY), min(12.0, obs.cold_s * 0.35 + 2.0))
    drain_rate = obs.waiting / drain_s if obs.waiting > 0 else 0.0

    # Target ~85% utilization when queue is empty to leave headroom before a burst spikes wait times.
    base_workers = projected_lam / (0.85 * cap)
    drain_workers = drain_rate / cap
    desired = max(MIN_WORKERS, min(MAX_WORKERS, math.ceil(base_workers + drain_workers)))

    # Keep workers that are already warming up if there is still backlog or high load.
    if obs.starting > 0 and (obs.waiting > 0 or obs.running >= 0.75 * obs.ready * cap):
        desired = max(desired, obs.ready + obs.starting)

    # Stabilize scale-down to avoid discarding workers and re-paying cold_s on brief dips.
    hold_window = max(10.0, min(30.0, obs.cold_s * 0.75))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= hold_window]

    current = obs.ready + obs.starting
    if desired < current:
        # Allow faster scale-down only when queue is empty and utilization has been low.
        if obs.waiting == 0 and obs.running <= 0.45 * obs.ready * cap:
            recent = [d for t, d in hist if obs.t - t <= DECIDE_EVERY]
            desired = max(recent) if recent else desired
        else:
            desired = max(d for _, d in hist)

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
