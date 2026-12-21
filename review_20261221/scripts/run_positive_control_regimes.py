"""Three prespecified, constructed cases for checking forecast use in the harness.

The event-informed arm uses the event labels assigned to contacts. This is a
functional positive control, not an estimate of deployable or field benefit.
"""
from __future__ import annotations

import math
from review_common import ROOT, dump, sha
import pandas as pd
import review_scheduler as engine
import run_review_geometry as base

OUT = ROOT / "results/positive_control_regimes_20261216_v1"
POPULATION = (0.95,) * 12
EARLY_EVENT = (1.0,) + (0.0,) * 11
STABLE = (1.0,) * 12

REGIMES = (
    dict(regime="simultaneous_standard", payload_seconds=650.0, deadline=1200.0,
         early_start=0.0, early_end=700.0, stable_start=0.0, stable_end=700.0,
         early_event=300.0),
    dict(regime="simultaneous_long_payload", payload_seconds=850.0, deadline=1500.0,
         early_start=0.0, early_end=900.0, stable_start=0.0, stable_end=900.0,
         early_event=300.0),
    dict(regime="delayed_stable_window", payload_seconds=650.0, deadline=1200.0,
         early_start=0.0, early_end=700.0, stable_start=300.0, stable_end=1000.0,
         early_event=300.0),
)


def simulate(regime, informed):
    rate = 0.00625
    volume = regime["payload_seconds"] * rate
    task = {"req": {"id": "req", "priority": 5, "deadline": regime["deadline"],
                     "atoms": [{"volume": volume}]}}
    jobs = [{"id": "req", "task": "req", "sat": "sat1", "ready": 0.0,
             "deadline": regime["deadline"], "priority": 5, "volume": volume}]
    early_curve = EARLY_EVENT if informed else POPULATION
    stable_curve = STABLE if informed else POPULATION
    contacts = [
        base.q.PublicContact("Z_early", "sat1", "gsA", regime["early_start"], regime["early_end"],
                             rate, early_curve, early_curve),
        base.q.PublicContact("A_stable", "sat1", "gsB", regime["stable_start"], regime["stable_end"],
                             rate, stable_curve, stable_curve),
    ]
    hidden = {"Z_early": regime["early_event"], "A_stable": math.inf}
    result = engine.simulate(task, jobs, {}, contacts, hidden, {"sat1": 5.0}, "isotonic",
        load=1.0, overhead=10.0, capture_actions=True, reserve=False, forecast=True,
        reclaim="observed", planner="off", ack_delay=0.0)
    acknowledged = sum(row["acknowledged_bytes"] for row in result["acknowledgements"])
    return dict(
        first_contact=(result["actions"][0][2] if result["actions"] else None),
        acknowledged_gb=acknowledged,
        completed_requests=int(result["request_count_completed"]),
        action_count=len(result["actions"]),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {protocol_path}")
    protocol = dict(
        status="REGIMES_FROZEN_BEFORE_EXECUTION",
        date="2026-12-16",
        regimes=list(REGIMES),
        arms={"q0": "same population-style survival curve for both contacts",
              "q1": "contact-specific event-informed curve using the constructed event assignment"},
        outcomes=["first_contact", "acknowledged_gb", "completed_requests", "action_count"],
        interpretation="Constructed software/harness sensitivity only. q1 uses known event assignments; no population, external-validation, or operational claim is permitted.",
        no_tuning="Payloads, deadlines, windows, and event time are fixed in this protocol before running either arm.",
    )
    dump(protocol_path, protocol)
    rows = []
    for regime in REGIMES:
        for q_label, informed in (("q0_population", False), ("q1_event_informed", True)):
            rows.append({**regime, "arm": q_label, **simulate(regime, informed)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "results.csv", index=False)
    wide = frame.pivot(index="regime", columns="arm", values="completed_requests")
    manifest = dict(
        status="EXECUTED_CONSTRUCTED_POSITIVE_CONTROL",
        protocol_sha256=sha(protocol_path),
        results_sha256=sha(OUT / "results.csv"),
        regimes=len(REGIMES), runs=len(frame),
        q1_more_completions_in_regimes=int((wide["q1_event_informed"] > wide["q0_population"]).sum()),
        claim_boundary=protocol["interpretation"],
    )
    dump(OUT / "manifest.json", manifest)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
