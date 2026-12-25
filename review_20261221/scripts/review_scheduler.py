"""R61 rolling-horizon dispatch with unchanged R60 execution and CRR guards.

Public future plans are surrogates; actual completion/byte/identity outcomes
are verified separately. Planner-disabled mode preserves the R60 controller.
"""
from __future__ import annotations
import heapq
import math
from collections import defaultdict
import numpy as np
from r58_service_scheduler import (q, STOP_OFFSET, service_seconds, queue_order_key,
                                  build_public_reservation_plan, public_plan_signature)
from expected_service_controls import choose_job_action
from review_rolling_planner import choose_rolling_action


def empty_plan(tasks, jobs, fixed, contacts, storage, load, overhead):
    target=sorted(j["id"] for j in jobs if j["priority"]>=8)
    return dict(public_signature=public_plan_signature(tasks,jobs,fixed,contacts,storage,load,overhead,8),
                priority_threshold=8, planner_ordering="none", planner_policy="none",
                planner_assumption="no_reservations", admitted_job_ids=[],unadmitted_job_ids=target,
                target_job_ids=target,target_jobs=len(target),admitted_jobs=0,unadmitted_jobs=len(target),
                target_released_requests=sum(t["priority"]>=8 for t in tasks.values()),
                nominal_all_target_jobs_admitted=not target,reserved_payload_gb=0.,
                reserved_occupied_seconds=0.,slots=[])

def simulate(tasks, job_specs, fixed, contacts, hidden_onsets, storage, policy,
             load=1.0, overhead=10, capture_actions=False, ordering="protected_remaining",
             reservation_plan=None, priority_threshold=8, residual_rate=0.0, queue_key=None,
             *, reserve=True, forecast=True, completion_term=True, deadline_screen=True, capture_decisions=False, reclaim="none",
             planner="off", planning_horizon=1800., protect_high=True, protect_bytes=True,
             ack_delay=0., external_planner=None, rolling_options=None, alarm_lag=300.):
    if not math.isfinite(alarm_lag) or alarm_lag < 0:
        raise ValueError("invalid alarm lag")
    if not math.isfinite(ack_delay) or ack_delay < 0:
        raise ValueError("finite nonnegative ACK delay required")
    if planner not in ("off", "rolling"):
        raise ValueError("planner must be off or rolling")
    if planner == "rolling" and (policy != "isotonic" or not reserve or reclaim != "observed" or not completion_term or not deadline_screen):
        raise ValueError("rolling mode retains R60 reservations, observed CRR and full CAED components")
    if not math.isfinite(planning_horizon) or planning_horizon <= 0:
        raise ValueError("planning horizon must be finite and positive")
    if reclaim not in ("none", "alarm", "observed"):
        raise ValueError("reclaim must be none, alarm or observed")
    if not math.isfinite(residual_rate) or not 0 <= residual_rate < 1:
        raise ValueError("residual_rate must be finite in [0,1); unit residual changes full-ACK evidence")
    if ordering != "protected_remaining" or queue_key is not None:
        raise ValueError("R59 Phase1 has one joint dispatcher; use the frozen R58 engine for controls")
    if priority_threshold != 8:
        raise ValueError("R56 protected priority threshold is frozen at 8")
    plan = (reservation_plan if reservation_plan is not None else build_public_reservation_plan(
        tasks, job_specs, fixed, contacts, storage, policy, load, overhead, priority_threshold)) if reserve else empty_plan(
        tasks, job_specs, fixed, contacts, storage, load, overhead)
    decision_log = []
    planning_certificates = []
    planning_counts = dict(decisions=0, plans_evaluated=0, changed_first_actions=0,
                           deliberate_waits=0, reference_first_actions=0,
                           guard_rejections_high=0, guard_rejections_bytes=0, no_action_states=0,
                           projected_actions_total=0, projected_actions_max=0)
    planning_selected = defaultdict(int)
    expected_signature = public_plan_signature(tasks, job_specs, fixed, contacts, storage, load, overhead, priority_threshold)
    if plan["public_signature"] != expected_signature:
        raise ValueError("reservation plan does not match public simulation inputs")
    slots = plan["slots"]
    slot_events, released_slots = [], set()
    # These sets are updated only after public observations have arrived.
    observed_alarms, reclaimed_slots, reservation_releases = set(), set(), []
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
            push(onset + STOP_OFFSET + alarm_lag, "detect", c.key)
    for fixed_slots in fixed.values():
        for b, e in fixed_slots:
            push(b, "wake", "fixed")
            push(e, "wake", "fixed")
    for index, slot in enumerate(slots):
        push(slot["start"], "reservation", index)
        push(slot["end"], "wake", "reservation_end")
    active, busy, blocked = {}, {}, set()
    pending_ack = {}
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
        occupied += now - tx["start"]
        wasted += max(0, now - max(tx["start"], hidden_onsets[c.key]))
        setup_time += max(0, min(now, tx["payload_start"], hidden_onsets[c.key]) - tx["start"])
        payload_time += good_seconds
        # Physical reception and radio release precede controller knowledge.
        # An awaiting-ACK job cannot be dispatched or credited by the planner.
        pending_ack[txid] = (tx, now, amount, detected)
        job["status"] = "awaiting_ack"
        if ack_delay == 0:
            receive_ack(txid, now)
        else:
            push(now + ack_delay, "ack", txid)

    def receive_ack(txid, now):
        nonlocal delivered, stalls
        tx, received_at, amount, detected = pending_ack.pop(txid)
        c, job = tx["contact"], jobs[tx["job"]]
        state = info.setdefault(c.key, {})
        state["last_ack_time"] = now
        state["last_ack_bytes"] = amount
        full = amount >= tx["amount"] - 1e-8
        if full:
            state["usable_through"] = received_at
        else:
            # Stalled progress is visible only when this ACK arrives.
            blocked.add(c.key)
            stalls += 1
        if capture_actions:
            acknowledgement_log.append(dict(time=now, received_at=received_at, job=job["id"],
                                            contact=c.key, acknowledged_bytes=amount,
                                            full_progress=full, usable_through=state.get("usable_through")))
        job["remaining"] -= amount
        delivered += amount
        used[c.sat] -= amount
        job["status"] = "done" if job["remaining"] <= 1e-7 else "queued"
        if job["status"] != "done" and now >= job["deadline"]:
            used[c.sat] -= job["remaining"]
            job["status"] = "expired"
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
        pending = sum(j["remaining"] for j in jobs.values() if j["status"] in ("queued", "active", "awaiting_ack"))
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
        observed_alarms.update(newly_detected)
        for txid, tx in list(active.items()):
            if tx["contact"].key in newly_detected:
                finish(txid, now, True)
        for _, _, kind, key in batch:
            if kind == "finish":
                finish(key, now)
            elif kind == "ack":
                receive_ack(key, now)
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
        # Reclaim after this batch's alarms and ACKs, before any new dispatch.
        # A completed owner already releases its slots under the frozen rule.
        # The invalidated contact cannot be selected again by this engine, but
        # the released pair can be used by a different compatible action.
        known_unusable = (observed_alarms if reclaim == "alarm" else
                          blocked if reclaim == "observed" else set())
        for index, slot in enumerate(slots):
            if (index not in reclaimed_slots and index not in released_slots and
                    slot["end"] > now and slot["contact"] in known_unusable and
                    jobs[slot["job"]]["status"] != "done"):
                reclaimed_slots.add(index)
                reservation_releases.append(dict(
                    slot_index=index, time=now,
                    reason=("observed_alarm" if slot["contact"] in observed_alarms
                            else "partial_ack"),
                    evidence_contact=slot["contact"]))
        guarded = {key: list(value) for key, value in fixed.items()}
        forced = {}
        for index, slot in enumerate(slots):
            job = jobs[slot["job"]]
            if slot["start"] == now:
                reason = ("released_complete" if job["status"] == "done" else
                          "released_observed_block" if index in reclaimed_slots else
                          "contact_blocked" if slot["contact"] in blocked else
                          "job_unavailable" if job["status"] != "queued" or job["available"] > now else
                          "execute")
                event = dict(slot_index=index, time=now, status=reason, executed_duration=0.)
                slot_events.append(event)
                if reason == "execute":
                    forced[job["id"]] = (index, slot, event)
            if job["status"] != "done" and index not in reclaimed_slots and slot["end"] > now:
                c = by_id[slot["contact"]]
                for resource in ("sat:" + c.sat, "gs:" + c.gs):
                    guarded.setdefault(resource, []).append((slot["start"], slot["end"]))
        guarded = {key: sorted(value) for key, value in guarded.items()}
        pending = {j["id"]:j for j in jobs.values() if j["status"] == "queued" and
                   j["available"] <= now < j["deadline"]}
        while pending:
            due = [j for jid,j in pending.items() if jid in forced]
            if due:
                j = min(due, key=lambda job: queue_order_key(job, nominal_rates[job["sat"]]))
                pending.pop(j["id"])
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
                public_diagnostic = {} if capture_decisions else None
                if external_planner is not None:
                    selected, wait_until = external_planner(
                        list(jobs.values()), contacts, now, busy, blocked, guarded, info,
                        overhead, residual_rate, fixed, slots, active, storage)
                    if wait_until is not None:
                        if wait_until <= now + 1e-8:
                            raise AssertionError("external planner wait must advance time")
                        push(wait_until, "wake", "external_wait")
                elif planner == "off":
                    selected = choose_job_action(list(pending.values()), contacts, now, busy, blocked,
                        guarded, info, overhead, residual_rate, forecast=forecast,
                        completion_term=completion_term, deadline_screen=deadline_screen,
                        hard_fixed=fixed, policy=policy, diagnostic=public_diagnostic,alarm_lag_s=alarm_lag)
                else:
                    live = [dict(slot_index=i, **slot) for i,slot in enumerate(slots)
                            if slot["end"] > now and i not in reclaimed_slots and
                            jobs[slot["job"]]["status"] != "done"]
                    inflight = [dict(job=tx["job"], contact=tx["contact"].key,
                                    start=tx["start"], payload_start=tx["payload_start"],
                                    amount=tx["amount"], planned_end=tx["planned_end"])
                                for tx in active.values()]
                    planned = choose_rolling_action(list(jobs.values()), contacts, now, busy, blocked,
                        guarded, info, overhead, residual_rate, hard_fixed=fixed,
                        live_slots=live, active_actions=inflight, forecast=forecast,
                        protect_high=protect_high, protect_bytes=protect_bytes,
                        horizon=planning_horizon, storage=storage, alarm_lag_s=alarm_lag, **(rolling_options or {}),
                        diagnostic=public_diagnostic)
                    diag = planned["diagnostic"]
                    planning_counts["decisions"] += 1
                    planning_counts["plans_evaluated"] += diag.get("plans_evaluated", 0)
                    changed = bool(diag.get("changed_first_action", False))
                    waiting = bool(diag.get("wait_selected", False))
                    planning_counts["changed_first_actions"] += changed
                    planning_counts["deliberate_waits"] += waiting
                    planning_counts["reference_first_actions"] += not changed and not waiting and planned["action"] is not None
                    planning_counts["no_action_states"] += planned["action"] is None and not waiting
                    projected = int(diag.get("projected_actions", 0))
                    planning_counts["projected_actions_total"] += projected
                    planning_counts["projected_actions_max"] = max(planning_counts["projected_actions_max"], projected)
                    for name in ("high", "bytes"):
                        planning_counts["guard_rejections_"+name] += diag.get("guard_rejections", {}).get(name, 0)
                    planning_selected[str(diag.get("selected_plan") or "none")] += 1
                    if "certificate" in diag and capture_actions:
                        planning_certificates.append(dict(decision_index=planning_counts["decisions"],
                            action_cursor=len(action_log), time=now, certificate=diag["certificate"]))
                    selected = planned["action"]
                    wait_until = planned.get("wait_until")
                    if selected is None and wait_until is not None:
                        if not math.isfinite(wait_until) or wait_until <= now+1e-8:
                            raise AssertionError("rolling wait must schedule a strictly future public wake")
                        push(wait_until, "wake", "rolling_wait")
                if selected is None:
                    break
                jid, c, duration = selected
                j = pending.pop(jid)
                choice = c, duration
                if capture_decisions:
                    decision_log.append(dict(time=now, **public_diagnostic))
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
                                payload_start=now + overhead, planned_end=end,
                                amount=min(j["remaining"], duration * c.rate_gb_s))
            for resource in ("sat:" + c.sat, "gs:" + c.gs):
                if resource in busy:
                    raise AssertionError(f"double resource booking: time={now}, job={j['id']}, contact={c.key}, resource={resource}, busy={busy}, planner={type(external_planner).__name__}")
                busy[resource] = txid
            j["status"] = "active"
            push(end, "finish", txid)
            if capture_actions:
                action_log.append((now, j["id"], c.key, duration))
    if active or busy or pending_ack:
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
    result = dict(ack_delay=ack_delay, residual_rate=residual_rate, effective_payload_seconds=effective_payload,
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
        causally_released_slots=len(released_slots | reclaimed_slots),
        actual_admitted_jobs_completed=sum(jobs[key]["status"] == "done" for key in plan["admitted_job_ids"]))
    if capture_actions:
        result["reservation_slots"] = slots
        result["reservation_events"] = slot_events
    result["phase1"] = dict(reserve=reserve, forecast=forecast, completion_term=completion_term,
                            deadline_screen=deadline_screen, reservation_design="frozen_R56_static")
    if reclaim != "none":
        # Mark the changed guard design explicitly: a static-only accounting
        # tool must reject this trace rather than silently retaining old guards.
        result["phase1"]["reservation_design"] = "causal_observed_block_release"
        result["phase2"] = dict(reclaim=reclaim,
            reservation_design="causal_observed_block_release",
            observed_block_released_slots=len(reclaimed_slots))
        if capture_actions:
            result["reservation_releases"] = reservation_releases
    if planner == "rolling":
        result["phase3"] = dict(planner="rolling_portfolio", requested_horizon=planning_horizon,
                                protect_high=protect_high, protect_bytes=protect_bytes,
                                **planning_counts, selected_plans=dict(planning_selected))
        if capture_actions:
            result["planning_certificates"] = planning_certificates
    if capture_decisions: result["decisions"] = decision_log
    return result
