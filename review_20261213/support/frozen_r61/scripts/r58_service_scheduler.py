#!/usr/bin/env python3
"""R58 isolated R55/R56 engine with declared residual post-QoS service.

At residual_rate=0 historical fields/traces reproduce the frozen engine. At
positive residual rates legacy time counters are regions relative to onset,
not a partition into useful versus wasted transmission. Monitoring is unchanged:
alarm at onset+300 or a partial ACK permanently blocks, with no recovery model.
"""
from __future__ import annotations
from r56_protected_scheduler import (build_public_reservation_plan,
                                     public_plan_signature)
import heapq
import math
from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np
import run_r38_queue as q

# R54 uses the existing right-edge timing convention.
STOP_OFFSET = 0
ORIGINAL_SIMULATOR_SHA256 = "c228501e4714baa30ca716d1f115aed9d2862ce4862aa9324bd765d4ed67f652"
PARENT_R54_MODULE_SHA256 = "a222b928d68912a1c5734833c565a2470d69a37714f02340b1e9b23f6e66c69b"
ORDERINGS = ("original", "remaining", "feasible_remaining",
             "weighted_remaining", "priority_remaining")
CAPACITY_TOLERANCE_GB = 1e-7


def queue_order_key(job: Mapping, nominal_rate: float) -> tuple:
    """Shortest remaining nominal processing time, retaining original ties."""
    if not math.isfinite(nominal_rate) or nominal_rate < 0:
        raise ValueError("nominal rate must be finite and nonnegative")
    processing = max(0., float(job["remaining"])) / nominal_rate if nominal_rate > 0 else float("inf")
    return processing, job["deadline"], -job["priority"], job["id"]


def priority_queue_order_key(job: Mapping, nominal_rate: float, ordering: str) -> tuple:
    """Fixed positive-priority weighting or strict-priority continuation.

    Inputs are currently acknowledged remaining work, declared nominal rate,
    deadline, priority and identity. No future stop or episode outcome enters.
    Neither rule guarantees preservation of any priority class's final outcome.
    """
    if ordering not in ("weighted_remaining", "priority_remaining"):
        raise ValueError(f"unknown priority ordering: {ordering}")
    priority = float(job["priority"])
    if not math.isfinite(priority) or priority <= 0:
        raise ValueError("new priority orderings require finite positive task priority")
    processing, deadline, negative_priority, identity = queue_order_key(job, nominal_rate)
    if ordering == "weighted_remaining":
        return processing / priority, deadline, negative_priority, identity
    return deadline, negative_priority, processing, identity


def public_capacity_gb(contacts: Iterable, now: float, deadline: float,
                       fixed_intervals: Iterable = (), blocked: Iterable = ()) -> float:
    """Optimistic future payload capacity using public geometry only.

    One satellite transmits at at most the greatest nominal contact rate at
    each instant. Fixed satellite-busy intervals contribute no capacity.
    Observed blocked contacts are excluded. Setup, ground-station contention,
    future task competition and unknown future service failures are relaxed.
    Hence insufficient capacity proves infeasibility; sufficient capacity does
    not establish that an actual schedule exists.
    """
    if not math.isfinite(now) or not math.isfinite(deadline):
        raise ValueError("finite current time and deadline required")
    if deadline <= now:
        return 0.
    blocked = set(blocked)
    events = defaultdict(list)
    for index, contact in enumerate(contacts):
        rate = float(contact.rate_gb_s)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("finite nonnegative nominal contact rates required")
        if contact.key in blocked or rate == 0:
            continue
        left, right = max(now, contact.start), min(deadline, contact.end)
        if left < right:
            events[left].append((1, index, rate))
            events[right].append((-1, index, rate))
    for left, right in fixed_intervals:
        left, right = max(now, left), min(deadline, right)
        if left < right:
            events[left].append((2, -1, 0.))
            events[right].append((-2, -1, 0.))
    active, rates, fixed_depth = set(), [], 0
    previous, contributions = now, []
    for time in sorted(events):
        if not fixed_depth and rates:
            contributions.append((time - previous) * -rates[0][0])
        for kind, index, rate in events[time]:
            if kind == 1:
                active.add(index)
                heapq.heappush(rates, (-rate, index))
            elif kind == -1:
                active.discard(index)
            else:
                fixed_depth += 1 if kind == 2 else -1
        while rates and rates[0][1] not in active:
            heapq.heappop(rates)
        assert fixed_depth >= 0
        previous = time
    assert fixed_depth == 0
    return math.fsum(contributions)


def _simulate_unprotected(tasks, job_specs, fixed, contacts, hidden_onsets, storage, policy,
             load=1.0, overhead=10, capture_actions=False, ordering="original", residual_rate=0.0, queue_key=None):
    if ordering not in ORDERINGS and queue_key is None:
        raise ValueError(f"unknown queue ordering: {ordering}")
    # Inputs here contain no assigned stop times, targets or future outcomes.
    contacts_by_sat = defaultdict(list)
    nominal_rates = defaultdict(float)
    for contact in contacts:
        contacts_by_sat[contact.sat].append(contact)
        nominal_rates[contact.sat] = max(nominal_rates[contact.sat], contact.rate_gb_s)
    capacity_screen_skips = 0
    jobs = {s["id"]: {**s, "volume": s["volume"] * load,
                      "remaining": s["volume"] * load, "status": "unready",
                      "available": s["ready"]} for s in job_specs}
    by_id = {c.key: c for c in contacts}
    events, serial = [], 0
    def push(time, kind, key):
        nonlocal serial
        serial += 1
        heapq.heappush(events, (float(time), serial, kind, key))
    for job in jobs.values():
        push(job["ready"], "ready", job["id"])
        push(job["deadline"], "deadline", job["id"])
    for c in contacts:
        push(c.start, "wake", c.key)
        push(c.end, "wake", c.key)
        onset = hidden_onsets[c.key]
        if onset < c.end:
            push(onset + STOP_OFFSET + 300, "detect", c.key)
    for slots in fixed.values():
        for b, e in slots:
            push(b, "wake", "fixed")
            push(e, "wake", "fixed")
    active, busy, blocked = {}, {}, set()
    used = {sat: 0.0 for sat in storage}
    occupied = wasted = delivered = payload_time = setup_time = 0.0
    effective_payload = post_onset_payload = post_onset_delivered = all_setup = 0.0
    count = rejects = 0
    alarms = stalls = recoveries = 0
    info = {}
    diagnostics = {name: 0 for name in ("comparison_states", "different_windows", "different_actions",
                   "same_window_different_chunk", "frozen_score_ties", "isotonic_score_ties",
                   "candidate_action_total", "candidate_window_total", "single_action_states")}
    durations = []
    boundary_crossings = 0
    backlog_area = max_backlog = 0.0
    horizon = max(j["deadline"] for j in jobs.values())
    action_log, intervals = [], []
    acknowledgement_log = []
    clock = -float("inf")

    def finish(txid, now, detected=False):
        nonlocal occupied, wasted, delivered, stalls, payload_time, setup_time
        nonlocal effective_payload, post_onset_payload, post_onset_delivered, all_setup
        tx = active.pop(txid, None)
        if tx is None:
            return
        c, job = tx["contact"], jobs[tx["job"]]
        for resource in ("sat:" + c.sat, "gs:" + c.gs):
            if busy.get(resource) != txid:
                raise AssertionError("resource owner mismatch")
            del busy[resource]
            intervals.append((resource, tx["start"], now))
        good_seconds = max(0, min(now, hidden_onsets[c.key]) - tx["payload_start"])
        equivalent_seconds = service_seconds(tx["payload_start"], now, hidden_onsets[c.key], residual_rate)
        amount = min(job["remaining"], tx["amount"], equivalent_seconds * c.rate_gb_s)
        after_seconds = max(0.0, now - max(tx["payload_start"], hidden_onsets[c.key]))
        effective_payload += equivalent_seconds
        post_onset_payload += after_seconds
        post_onset_delivered += max(0.0, amount - good_seconds * c.rate_gb_s)
        all_setup += max(0.0, min(now, tx["payload_start"]) - tx["start"])
        state = info.setdefault(c.key, {})
        state["last_ack_time"] = now
        state["last_ack_bytes"] = amount
        full = amount >= tx["amount"] - 1e-8
        if full:
            state["usable_through"] = now
        else:
            # Stalled progress is visible only when this ACK arrives.
            blocked.add(c.key)
            stalls += 1
        if capture_actions:
            acknowledgement_log.append(dict(time=now, contact=c.key, acknowledged_bytes=amount,
                                            full_progress=full, usable_through=state.get("usable_through")))
        job["remaining"] -= amount
        delivered += amount
        used[c.sat] -= amount
        occupied += now - tx["start"]
        wasted += max(0, now - max(tx["start"], hidden_onsets[c.key]))
        setup_time += max(0, min(now, tx["payload_start"], hidden_onsets[c.key]) - tx["start"])
        payload_time += good_seconds
        job["status"] = "done" if job["remaining"] <= 1e-7 else "queued"
        if detected or not full:
            job["needs_recovery"] = job["remaining"] > 1e-7
            job["available"] = now + 10
            push(now + 10, "wake", "switch")
        if used[c.sat] < -1e-6:
            raise AssertionError("negative queue storage")

    while events:
        capacity_cache = {}
        now = events[0][0]
        if now < clock:
            raise AssertionError("clock reversal")
        pending = sum(j["remaining"] for j in jobs.values() if j["status"] in ("queued", "active"))
        if math.isfinite(clock):
            backlog_area += pending * max(0, min(now, horizon) - min(clock, horizon))
        max_backlog = max(max_backlog, pending)
        clock = now
        batch = []
        while events and events[0][0] == now:
            batch.append(heapq.heappop(events))
        # Detection takes precedence over a simultaneous completion, independent
        # of heap insertion order; its switching delay applies in either case.
        newly_detected = {key for _, _, kind, key in batch if kind == "detect"}
        alarms += len(newly_detected)
        blocked.update(newly_detected)
        for txid, tx in list(active.items()):
            if tx["contact"].key in newly_detected:
                finish(txid, now, True)
        for _, _, kind, key in batch:
            if kind == "finish":
                finish(key, now)
        for _, _, kind, key in batch:
            if kind == "ready":
                j = jobs[key]
                if used[j["sat"]] + j["remaining"] > storage[j["sat"]] + 1e-7:
                    j["status"] = "rejected"
                    rejects += 1
                else:
                    used[j["sat"]] += j["remaining"]
                    j["status"] = "queued"
            elif kind == "deadline":
                j = jobs[key]
                if j["status"] == "queued":
                    used[j["sat"]] -= j["remaining"]
                    j["status"] = "expired"
        queued = sorted((j for j in jobs.values() if j["status"] == "queued" and
                         j["available"] <= now < j["deadline"]),
                        key=(lambda j: queue_key(j, nominal_rates[j["sat"]], now)) if queue_key is not None else
                        (lambda j: (j["deadline"], -j["priority"], j["id"])) if ordering == "original" else
                        (lambda j: priority_queue_order_key(j, nominal_rates[j["sat"]], ordering))
                        if ordering in ("weighted_remaining", "priority_remaining") else
                        (lambda j: queue_order_key(j, nominal_rates[j["sat"]])))
        for j in queued:
            if ordering == "feasible_remaining":
                capacity_key = (j["sat"], j["deadline"])
                if capacity_key not in capacity_cache:
                    capacity_cache[capacity_key] = public_capacity_gb(
                        contacts_by_sat[j["sat"]], now, j["deadline"],
                        fixed.get("sat:" + j["sat"], ()), blocked)
                if j["remaining"] > capacity_cache[capacity_key] + CAPACITY_TOLERANCE_GB:
                    capacity_screen_skips += 1
                    continue
            choice = q.select_action(j, contacts, now, busy, blocked, fixed, policy, overhead, info, diagnostics)
            if choice is None:
                continue
            c, duration = choice
            if j.pop("needs_recovery", False):
                recoveries += 1
            durations.append(duration)
            left = now + overhead - c.start + STOP_OFFSET
            right = left + duration
            boundary_crossings += int(math.floor(np.nextafter(right, -np.inf) / 300) > math.floor(left / 300))
            count += 1
            txid = count
            end = now + overhead + duration
            if not (c.start <= now < end <= min(c.end, j["deadline"]) + 1e-8):
                raise AssertionError("deadline or contact violation")
            active[txid] = dict(job=j["id"], contact=c, start=now,
                                payload_start=now + overhead,
                                amount=min(j["remaining"], duration * c.rate_gb_s))
            for resource in ("sat:" + c.sat, "gs:" + c.gs):
                if resource in busy:
                    raise AssertionError("double resource booking")
                busy[resource] = txid
            j["status"] = "active"
            push(end, "finish", txid)
            if capture_actions:
                action_log.append((now, j["id"], c.key, duration))
    if active or busy:
        raise AssertionError("unfinished engine reservations")
    for resource in {r for r, _, _ in intervals}:
        slots = sorted([(b, e) for r, b, e in intervals if r == resource] + fixed.get(resource, []))
        if any(e > bb + 1e-7 for (_, e), (bb, _) in zip(slots, slots[1:])):
            raise AssertionError("independent overlap check failed")
    task_jobs = {}
    for j in jobs.values():
        if not -1e-6 <= j["remaining"] <= j["volume"] + 1e-6:
            raise AssertionError("byte conservation failed")
        task_jobs.setdefault(j["task"], []).append(j)
    completed = sum(tasks[tid]["priority"] for tid, group in task_jobs.items()
                    if all(j["status"] == "done" for j in group))
    # All released input tasks stay in denominators, not only the scaffold.
    all_volume = sum(a["volume"] for t in tasks.values() for a in t["atoms"]) * load
    if not np.isclose(occupied, payload_time + setup_time + wasted, atol=1e-6, rtol=0):
        raise AssertionError("occupied time does not partition")
    result = dict(residual_rate=residual_rate, effective_payload_seconds=effective_payload,
                  post_onset_payload_seconds=post_onset_payload,
                  post_onset_delivered_gb=post_onset_delivered, setup_seconds_all=all_setup,
                  payload_seconds=payload_time, pre_stop_setup_seconds=setup_time, post_stop_seconds=wasted,
                  priority=completed / sum(t["priority"] for t in tasks.values()),
                  goodput=delivered / all_volume, chunks=count, storage_rejections=rejects,
                  occupied_seconds=occupied, post_onset_fraction=wasted / max(occupied, 1),
                  request_count_completed=sum(all(j["status"] == "done" for j in group) for group in task_jobs.values()),
                  released_requests=len(tasks), scaffold_requests=len(task_jobs),
                  mean_backlog_gb=backlog_area / max(horizon, 1), max_backlog_gb=max_backlog,
                  confirmed_alarms=alarms, stalled_acks=stalls, recovery_starts=recoveries,
                  boundary_crossing_chunks=boundary_crossings,
                  chunk_seconds_p10=float(np.quantile(durations, .1)) if durations else 0,
                  chunk_seconds_median=float(np.median(durations)) if durations else 0,
                  chunk_seconds_p90=float(np.quantile(durations, .9)) if durations else 0,
                  chunks_le_5min=sum(d <= 300+1e-7 for d in durations),
                  chunks_5_10min=sum(300+1e-7 < d <= 600+1e-7 for d in durations),
                  chunks_gt_10min=sum(d > 600+1e-7 for d in durations), **diagnostics)
    if capture_actions:
        result["actions"] = action_log
        result["acknowledgements"] = acknowledgement_log
    result["job_outcomes"] = {key: {name: job[name] for name in
                                      ("id", "task", "sat", "status", "remaining", "volume", "deadline", "priority")}
                              for key, job in jobs.items()}
    result["capacity_screen_skips"] = capacity_screen_skips
    return result


def service_seconds(payload_start, end, onset, residual_rate):
    """Exact integrated nominal-rate-equivalent payload duration."""
    if not math.isfinite(residual_rate) or not 0 <= residual_rate <= 1:
        raise ValueError("residual_rate must be finite and between zero and one")
    if end < payload_start:
        return 0.0
    before = max(0.0, min(end, onset) - payload_start)
    after = max(0.0, end - max(payload_start, onset))
    return before + residual_rate * after

def simulate(tasks, job_specs, fixed, contacts, hidden_onsets, storage, policy,
             load=1.0, overhead=10, capture_actions=False, ordering="protected_remaining",
             reservation_plan=None, priority_threshold=8, residual_rate=0.0, queue_key=None):
    if not math.isfinite(residual_rate) or not 0 <= residual_rate <= 1:
        raise ValueError("residual_rate must be finite and between zero and one")
    if ordering != "protected_remaining":
        return _simulate_unprotected(tasks, job_specs, fixed, contacts, hidden_onsets, storage,
                               policy, load, overhead, capture_actions, ordering, residual_rate, queue_key)
    if priority_threshold != 8:
        raise ValueError("R56 protected priority threshold is frozen at 8")
    plan = reservation_plan if reservation_plan is not None else build_public_reservation_plan(
        tasks, job_specs, fixed, contacts, storage, policy, load, overhead, priority_threshold)
    expected_signature = public_plan_signature(tasks, job_specs, fixed, contacts, storage, load, overhead, priority_threshold)
    if plan["public_signature"] != expected_signature:
        raise ValueError("reservation plan does not match public simulation inputs")
    slots = plan["slots"]
    slot_events, released_slots = [], set()
    forced_count = 0
    # Inputs here contain no assigned stop times, targets or future outcomes.
    contacts_by_sat = defaultdict(list)
    nominal_rates = defaultdict(float)
    for contact in contacts:
        contacts_by_sat[contact.sat].append(contact)
        nominal_rates[contact.sat] = max(nominal_rates[contact.sat], contact.rate_gb_s)
    capacity_screen_skips = 0
    jobs = {s["id"]: {**s, "volume": s["volume"] * load,
                      "remaining": s["volume"] * load, "status": "unready",
                      "available": s["ready"]} for s in job_specs}
    by_id = {c.key: c for c in contacts}
    events, serial = [], 0
    def push(time, kind, key):
        nonlocal serial
        serial += 1
        heapq.heappush(events, (float(time), serial, kind, key))
    for job in jobs.values():
        push(job["ready"], "ready", job["id"])
        push(job["deadline"], "deadline", job["id"])
    for c in contacts:
        push(c.start, "wake", c.key)
        push(c.end, "wake", c.key)
        onset = hidden_onsets[c.key]
        if onset < c.end:
            push(onset + STOP_OFFSET + 300, "detect", c.key)
    for fixed_slots in fixed.values():
        for b, e in fixed_slots:
            push(b, "wake", "fixed")
            push(e, "wake", "fixed")
    for index, slot in enumerate(slots):
        push(slot["start"], "reservation", index)
        push(slot["end"], "wake", "reservation_end")
    active, busy, blocked = {}, {}, set()
    used = {sat: 0.0 for sat in storage}
    occupied = wasted = delivered = payload_time = setup_time = 0.0
    effective_payload = post_onset_payload = post_onset_delivered = all_setup = 0.0
    count = rejects = 0
    alarms = stalls = recoveries = 0
    info = {}
    diagnostics = {name: 0 for name in ("comparison_states", "different_windows", "different_actions",
                   "same_window_different_chunk", "frozen_score_ties", "isotonic_score_ties",
                   "candidate_action_total", "candidate_window_total", "single_action_states")}
    durations = []
    boundary_crossings = 0
    backlog_area = max_backlog = 0.0
    horizon = max(j["deadline"] for j in jobs.values())
    action_log, intervals = [], []
    acknowledgement_log = []
    clock = -float("inf")

    def finish(txid, now, detected=False):
        nonlocal occupied, wasted, delivered, stalls, payload_time, setup_time
        nonlocal effective_payload, post_onset_payload, post_onset_delivered, all_setup
        tx = active.pop(txid, None)
        if tx is None:
            return
        c, job = tx["contact"], jobs[tx["job"]]
        for resource in ("sat:" + c.sat, "gs:" + c.gs):
            if busy.get(resource) != txid:
                raise AssertionError("resource owner mismatch")
            del busy[resource]
            intervals.append((resource, tx["start"], now))
        good_seconds = max(0, min(now, hidden_onsets[c.key]) - tx["payload_start"])
        equivalent_seconds = service_seconds(tx["payload_start"], now, hidden_onsets[c.key], residual_rate)
        amount = min(job["remaining"], tx["amount"], equivalent_seconds * c.rate_gb_s)
        after_seconds = max(0.0, now - max(tx["payload_start"], hidden_onsets[c.key]))
        effective_payload += equivalent_seconds
        post_onset_payload += after_seconds
        post_onset_delivered += max(0.0, amount - good_seconds * c.rate_gb_s)
        all_setup += max(0.0, min(now, tx["payload_start"]) - tx["start"])
        state = info.setdefault(c.key, {})
        state["last_ack_time"] = now
        state["last_ack_bytes"] = amount
        full = amount >= tx["amount"] - 1e-8
        if full:
            state["usable_through"] = now
        else:
            # Stalled progress is visible only when this ACK arrives.
            blocked.add(c.key)
            stalls += 1
        if capture_actions:
            acknowledgement_log.append(dict(time=now, contact=c.key, acknowledged_bytes=amount,
                                            full_progress=full, usable_through=state.get("usable_through")))
        job["remaining"] -= amount
        delivered += amount
        used[c.sat] -= amount
        occupied += now - tx["start"]
        wasted += max(0, now - max(tx["start"], hidden_onsets[c.key]))
        setup_time += max(0, min(now, tx["payload_start"], hidden_onsets[c.key]) - tx["start"])
        payload_time += good_seconds
        job["status"] = "done" if job["remaining"] <= 1e-7 else "queued"
        if job["status"] == "done":
            # Only an actual completed ACK releases this owner's future resources.
            released_slots.update(i for i, slot in enumerate(slots)
                                  if slot["job"] == job["id"] and slot["end"] > now)
        if detected or not full:
            job["needs_recovery"] = job["remaining"] > 1e-7
            job["available"] = now + 10
            push(now + 10, "wake", "switch")
        if used[c.sat] < -1e-6:
            raise AssertionError("negative queue storage")

    while events:
        capacity_cache = {}
        now = events[0][0]
        if now < clock:
            raise AssertionError("clock reversal")
        pending = sum(j["remaining"] for j in jobs.values() if j["status"] in ("queued", "active"))
        if math.isfinite(clock):
            backlog_area += pending * max(0, min(now, horizon) - min(clock, horizon))
        max_backlog = max(max_backlog, pending)
        clock = now
        batch = []
        while events and events[0][0] == now:
            batch.append(heapq.heappop(events))
        # Detection takes precedence over a simultaneous completion, independent
        # of heap insertion order; its switching delay applies in either case.
        newly_detected = {key for _, _, kind, key in batch if kind == "detect"}
        alarms += len(newly_detected)
        blocked.update(newly_detected)
        for txid, tx in list(active.items()):
            if tx["contact"].key in newly_detected:
                finish(txid, now, True)
        for _, _, kind, key in batch:
            if kind == "finish":
                finish(key, now)
        for _, _, kind, key in batch:
            if kind == "ready":
                j = jobs[key]
                if used[j["sat"]] + j["remaining"] > storage[j["sat"]] + 1e-7:
                    j["status"] = "rejected"
                    rejects += 1
                else:
                    used[j["sat"]] += j["remaining"]
                    j["status"] = "queued"
            elif kind == "deadline":
                j = jobs[key]
                if j["status"] == "queued":
                    used[j["sat"]] -= j["remaining"]
                    j["status"] = "expired"
        guarded = {key: list(value) for key, value in fixed.items()}
        forced = {}
        for index, slot in enumerate(slots):
            job = jobs[slot["job"]]
            if slot["start"] == now:
                reason = ("released_complete" if job["status"] == "done" else
                          "contact_blocked" if slot["contact"] in blocked else
                          "job_unavailable" if job["status"] != "queued" or job["available"] > now else
                          "execute")
                event = dict(slot_index=index, time=now, status=reason, executed_duration=0.)
                slot_events.append(event)
                if reason == "execute":
                    forced[job["id"]] = (index, slot, event)
            if job["status"] != "done" and slot["end"] > now:
                c = by_id[slot["contact"]]
                for resource in ("sat:" + c.sat, "gs:" + c.gs):
                    guarded.setdefault(resource, []).append((slot["start"], slot["end"]))
        guarded = {key: sorted(value) for key, value in guarded.items()}
        queued = sorted((j for j in jobs.values() if j["status"] == "queued" and
                         j["available"] <= now < j["deadline"]),
                        key=lambda j: (j["id"] not in forced, queue_order_key(j, nominal_rates[j["sat"]])))
        for j in queued:
            if j["id"] in forced:
                index, slot, event = forced[j["id"]]
                c = by_id[slot["contact"]]
                if any(resource in busy for resource in ("sat:" + c.sat, "gs:" + c.gs)):
                    raise AssertionError("an opportunistic action invaded a protected slot")
                duration = min(slot["duration"], j["remaining"] / c.rate_gb_s)
                if duration <= 1e-8:
                    event["status"] = "no_remaining_payload"
                    continue
                choice = c, duration
                event["status"] = "executed"
                event["executed_duration"] = duration
                forced_count += 1
            else:
                choice = q.select_action(j, contacts, now, busy, blocked, guarded, policy, overhead, info, diagnostics)
                if choice is None:
                    continue
            c, duration = choice
            if j.pop("needs_recovery", False):
                recoveries += 1
            durations.append(duration)
            left = now + overhead - c.start + STOP_OFFSET
            right = left + duration
            boundary_crossings += int(math.floor(np.nextafter(right, -np.inf) / 300) > math.floor(left / 300))
            count += 1
            txid = count
            end = now + overhead + duration
            if not (c.start <= now < end <= min(c.end, j["deadline"]) + 1e-8):
                raise AssertionError("deadline or contact violation")
            active[txid] = dict(job=j["id"], contact=c, start=now,
                                payload_start=now + overhead,
                                amount=min(j["remaining"], duration * c.rate_gb_s))
            for resource in ("sat:" + c.sat, "gs:" + c.gs):
                if resource in busy:
                    raise AssertionError("double resource booking")
                busy[resource] = txid
            j["status"] = "active"
            push(end, "finish", txid)
            if capture_actions:
                action_log.append((now, j["id"], c.key, duration))
    if active or busy:
        raise AssertionError("unfinished engine reservations")
    for resource in {r for r, _, _ in intervals}:
        resource_intervals = sorted([(b, e) for r, b, e in intervals if r == resource] + fixed.get(resource, []))
        if any(e > bb + 1e-7 for (_, e), (bb, _) in zip(resource_intervals, resource_intervals[1:])):
            raise AssertionError("independent overlap check failed")
    task_jobs = {}
    for j in jobs.values():
        if not -1e-6 <= j["remaining"] <= j["volume"] + 1e-6:
            raise AssertionError("byte conservation failed")
        task_jobs.setdefault(j["task"], []).append(j)
    completed = sum(tasks[tid]["priority"] for tid, group in task_jobs.items()
                    if all(j["status"] == "done" for j in group))
    # All released input tasks stay in denominators, not only the scaffold.
    all_volume = sum(a["volume"] for t in tasks.values() for a in t["atoms"]) * load
    if not np.isclose(occupied, payload_time + setup_time + wasted, atol=1e-6, rtol=0):
        raise AssertionError("occupied time does not partition")
    result = dict(residual_rate=residual_rate, effective_payload_seconds=effective_payload,
                  post_onset_payload_seconds=post_onset_payload,
                  post_onset_delivered_gb=post_onset_delivered, setup_seconds_all=all_setup,
                  payload_seconds=payload_time, pre_stop_setup_seconds=setup_time, post_stop_seconds=wasted,
                  priority=completed / sum(t["priority"] for t in tasks.values()),
                  goodput=delivered / all_volume, chunks=count, storage_rejections=rejects,
                  occupied_seconds=occupied, post_onset_fraction=wasted / max(occupied, 1),
                  request_count_completed=sum(all(j["status"] == "done" for j in group) for group in task_jobs.values()),
                  released_requests=len(tasks), scaffold_requests=len(task_jobs),
                  mean_backlog_gb=backlog_area / max(horizon, 1), max_backlog_gb=max_backlog,
                  confirmed_alarms=alarms, stalled_acks=stalls, recovery_starts=recoveries,
                  boundary_crossing_chunks=boundary_crossings,
                  chunk_seconds_p10=float(np.quantile(durations, .1)) if durations else 0,
                  chunk_seconds_median=float(np.median(durations)) if durations else 0,
                  chunk_seconds_p90=float(np.quantile(durations, .9)) if durations else 0,
                  chunks_le_5min=sum(d <= 300+1e-7 for d in durations),
                  chunks_5_10min=sum(300+1e-7 < d <= 600+1e-7 for d in durations),
                  chunks_gt_10min=sum(d > 600+1e-7 for d in durations), **diagnostics)
    if capture_actions:
        result["actions"] = action_log
        result["acknowledgements"] = acknowledgement_log
    result["job_outcomes"] = {key: {name: job[name] for name in
                                      ("id", "task", "sat", "status", "remaining", "volume", "deadline", "priority")}
                              for key, job in jobs.items()}
    result["capacity_screen_skips"] = capacity_screen_skips
    result["protection"] = {key: value for key, value in plan.items() if key != "slots"}
    result["protection"].update(forced_actions=forced_count,
        skipped_forced_slots=sum(event["status"] not in ("executed", "released_complete") for event in slot_events),
        released_slot_events=sum(event["status"] == "released_complete" for event in slot_events),
        causally_released_slots=len(released_slots),
        actual_admitted_jobs_completed=sum(jobs[key]["status"] == "done" for key in plan["admitted_job_ids"]))
    if capture_actions:
        result["reservation_slots"] = slots
        result["reservation_events"] = slot_events
    return result
