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
    """Queue- and cold-start-aware autoscaler for IO-bound workers."""
    cur = obs.ready + obs.starting
    cap = max(1e-6, obs.capacity)
    dt = max(1.0, obs.t - mem.get("prev_t", obs.t - DECIDE_EVERY))

    prev_waiting = mem.get("prev_waiting", 0)
    if obs.waiting > 0 or prev_waiting > 0:
        # When backlog exists, ready workers were saturated over dt.
        implied_rate = obs.ready * cap + (obs.waiting - prev_waiting) / dt
        inst_rate = max(float(obs.running), implied_rate)
    else:
        inst_rate = float(obs.running)

    ema_rate = mem.get("ema_rate")
    alpha = 0.45 if obs.waiting > 0 else 0.30
    ema_rate = inst_rate if ema_rate is None else (alpha * inst_rate + (1.0 - alpha) * ema_rate)

    # Proactive ramp + backlog drain: clear queued work within ~DECIDE_EVERY while covering smoothed rate.
    drain_window = max(3.0, float(DECIDE_EVERY))
    rate_target = max(inst_rate, ema_rate)
    if obs.waiting > 0:
        # Anticipate backlog growth while cold workers are starting, damped for very long cold starts.
        horizon = min(0.5 * obs.cold_s, 10.0)
        projected_wait = max(0.0, obs.waiting + (rate_target - obs.ready * cap) * horizon * 0.25)
        work_rate = rate_target / 0.90 + projected_wait / drain_window
    else:
        work_rate = ema_rate / 0.85

    desired = max(MIN_WORKERS, min(MAX_WORKERS, math.ceil(work_rate / cap)))

    # Stabilization window against premature scale-down (avoid paying cold start again).
    window = max(15.0, min(30.0, 0.75 * obs.cold_s + 10.0))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    hist = [(t, d) for t, d in hist if obs.t - t <= window]
    mem["recs"] = hist

    if desired < cur:
        if obs.waiting > 0:
            desired = cur
        else:
            desired = min(cur, max(d for _, d in hist))

    mem["prev_t"] = obs.t
    mem["prev_waiting"] = obs.waiting
    mem["ema_rate"] = ema_rate
    return max(MIN_WORKERS, min(MAX_WORKERS, int(desired)))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
