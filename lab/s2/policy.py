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
    """Scale on incoming demand + queue backlog while accounting for starting workers and cold-start cooldown."""
    prev_w = mem.get("prev_w")
    mem["prev_w"] = obs.waiting

    # Estimate instantaneous arrival rate (tasks/s): served throughput + queue growth rate.
    served_rate = obs.ready * obs.capacity if obs.waiting > 0 else min(obs.ready * obs.capacity, float(obs.running))
    if prev_w is None:
        inst_rate = served_rate + obs.waiting
    else:
        inst_rate = max(0.0, served_rate + (obs.waiting - prev_w) / DECIDE_EVERY)

    prev_rate = mem.get("rate", inst_rate)
    alpha = 0.65 if inst_rate >= prev_rate else 0.45
    est_rate = alpha * inst_rate + (1.0 - alpha) * prev_rate
    rate_slope = max(0.0, est_rate - prev_rate) / DECIDE_EVERY
    mem["rate"] = est_rate

    # Anticipate ramp ahead when cold start is significant, without over-provisioning short bursts.
    lookahead = min(15.0, 0.35 * obs.cold_s)
    projected_rate = est_rate + rate_slope * lookahead

    # Workers to sustain arrival rate with modest headroom + drain current queue within a target window.
    drain_s = max(float(DECIDE_EVERY), min(20.0, float(DECIDE_EVERY) + 0.35 * obs.cold_s))
    need_rate = projected_rate / (obs.capacity * 0.85)
    need_queue = obs.waiting / (obs.capacity * drain_s)
    desired = max(MIN_WORKERS, math.ceil(need_rate + need_queue))

    # Do not scale down while backlog is still material, and stabilize scale-downs to avoid cold-start thrash.
    current = obs.ready + obs.starting
    if obs.waiting > obs.capacity * 2:
        desired = max(desired, current)

    window = max(15.0, min(35.0, 0.8 * obs.cold_s + 10.0))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
