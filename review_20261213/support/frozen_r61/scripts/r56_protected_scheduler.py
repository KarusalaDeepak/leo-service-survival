#!/usr/bin/env python3
"""Frozen R56 public nominal reservation filter over R55 simulator physics.

Reservations protect opportunities for unfinished admitted priority >= 8 jobs;
unknown future service failures preclude any actual-completion guarantee.
"""
from __future__ import annotations
import hashlib
import heapq
import json
import math
from collections import defaultdict
import numpy as np
import r55_priority_scheduler as parent
import run_r38_queue as q

STOP_OFFSET = 0
PARENT_R55_MODULE_SHA256 = "4e65172371f2ca00da669e4070bbaa1b2e081ab36744a1ded5b9c68b25e88ad6"
ORDERINGS = (*parent.ORDERINGS, "protected_remaining")
queue_order_key = parent.queue_order_key
public_capacity_gb = parent.public_capacity_gb
CAPACITY_TOLERANCE_GB = parent.CAPACITY_TOLERANCE_GB


def public_plan_signature(tasks, job_specs, fixed, contacts, storage, load, overhead, priority_threshold=8):
    """Geometry/declared-demand identity; excludes forecasts and private stops."""
    public = dict(tasks=tasks, jobs=job_specs, fixed=fixed, storage=storage,
                  contacts=[(c.key,c.sat,c.gs,c.start,c.end,c.rate_gb_s) for c in contacts],
                  load=load, overhead=overhead, priority_threshold=priority_threshold)
    return hashlib.sha256(json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_public_reservation_plan(tasks, job_specs, fixed, contacts, storage, policy="isotonic",
                                  load=1.0, overhead=10, priority_threshold=8):
    """Public no-failure greedy certificate, never a global infeasibility test.

    `policy` is accepted for caller symmetry but the frozen planner always uses
    EDF contact/chunk choice and priority_remaining queue order. Known future
    readiness is public. All tasks remain in the unchanged engine denominators.
    """
    if priority_threshold != 8:
        raise ValueError("R56 protected priority threshold is frozen at 8")
    protected = [dict(job) for job in job_specs if job["priority"] >= priority_threshold]
    nominal = (parent.simulate(tasks, protected, fixed, contacts,
                              {c.key: float("inf") for c in contacts}, storage,
                              "edf", load, overhead, capture_actions=True,
                              ordering="priority_remaining") if protected else None)
    admitted = sorted(key for key, job in (nominal["job_outcomes"].items() if nominal else [])
                      if job["status"] == "done")
    admitted_set = set(admitted)
    slots = [dict(start=start, end=start+overhead+duration, job=job, contact=contact, duration=duration)
             for start,job,contact,duration in (nominal["actions"] if nominal else []) if job in admitted_set]
    by_contact = {c.key:c for c in contacts}
    target = sorted(job["id"] for job in protected)
    return dict(public_signature=public_plan_signature(tasks,job_specs,fixed,contacts,storage,load,overhead,priority_threshold),
                priority_threshold=priority_threshold, planner_ordering="priority_remaining", planner_policy="edf",
                planner_assumption="no_future_service_failures", admitted_job_ids=admitted,
                unadmitted_job_ids=sorted(set(target)-admitted_set), target_job_ids=target,
                target_jobs=len(target), admitted_jobs=len(admitted), unadmitted_jobs=len(target)-len(admitted),
                target_released_requests=sum(task["priority"] >= priority_threshold for task in tasks.values()),
                nominal_all_target_jobs_admitted=len(target)==len(admitted),
                reserved_payload_gb=math.fsum(slot["duration"]*by_contact[slot["contact"]].rate_gb_s for slot in slots),
                reserved_occupied_seconds=math.fsum(slot["end"]-slot["start"] for slot in slots),
                slots=slots)


def simulate(tasks, job_specs, fixed, contacts, hidden_onsets, storage, policy,
             load=1.0, overhead=10, capture_actions=False, ordering="protected_remaining",
             reservation_plan=None, priority_threshold=8):
    if ordering != "protected_remaining":
        return parent.simulate(tasks, job_specs, fixed, contacts, hidden_onsets, storage,
                               policy, load, overhead, capture_actions, ordering)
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
        amount = min(job["remaining"], tx["amount"], good_seconds * c.rate_gb_s)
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
    result = dict(payload_seconds=payload_time, pre_stop_setup_seconds=setup_time, post_stop_seconds=wasted,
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
