# R61 rolling-policy run records

This directory contains the frozen records for the R61 rolling-policy
diagnostic: 1,680 policy runs over eight constructed workload inputs, together
with paired summaries, precision and transition diagnostics, certificates,
run-level actions, simulated acknowledgements and request outcomes.

## Files

- `runs.csv`, `means.csv`, `paired_intervals.csv`: row-level run metrics and
  paired summaries.
- `full_traces.jsonl.gz`: 1,680 validated simulated action/receipt traces.
- `public_inputs.json`: the eight exact workload specifications, including
  contacts, requests and forecast values seen by the controllers.
- `nominal_certificates.json`: saved nominal reservation plans and validation
  records.
- `priority_classes.csv`, `identity_transitions.csv`, `precision.csv`:
  supporting outcome and decision diagnostics.
- `manifest.json`, `executed_source_hashes.json`: run counts, seeds, input and
  source checksums, and scope.
- `runtime_observations.csv`: host-dependent timing observations; these are
  not deterministic scientific outcomes.

## Exact rerun

The source tree is `review_20261213/support/frozen_r61/`. The matching frozen
forecast curve and EOS-Bench-derived overlay inputs are in
`review_20261221/inputs/r61/`; the WetLinks prediction derivative is already
available at `results/reviewer_prediction_release/`. Place the two files under
the corresponding source-tree paths, then run:

```sh
R61_ROOT=review_20261213/support/frozen_r61
mkdir -p "$R61_ROOT/results/r52_stable_isotonic" \
  "$R61_ROOT/results/reviewer_prediction_release" \
  "$R61_ROOT/support/paper3_reference/data/external/eos_bench"
cp review_20261221/inputs/r61/forecast_curves.csv \
  "$R61_ROOT/results/r52_stable_isotonic/forecast_curves.csv"
cp results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz \
  "$R61_ROOT/results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
cp review_20261221/inputs/r61/eos_s1_overlay.json \
  "$R61_ROOT/support/paper3_reference/data/external/eos_bench/eos_s1_overlay.json"
PAPER3_CODE_ROOT="$(pwd)/$R61_ROOT/support/paper3_reference" \
  python "$R61_ROOT/scripts/run_r61_rolling.py" \
  --output /tmp/r61-reproduction --workers 4
```

Use a new output directory. The full command reruns all 1,680 executions;
`--smoke` runs the reduced one-seed check. The frozen records remain unchanged.
The inputs and results reproduce this controlled simulation, not field or
mission-linked EO performance.

## Attribution and data terms

The forecast input and assigned service outcomes are derived from the WetLinks
reviewer prediction release, based on D. Laniewski et al., “WetLinks: A
Large-Scale Longitudinal Starlink Dataset with Contiguous Weather Data,” TMA
2024, DOI: 10.23919/TMA62044.2024.10558998. The upstream measurements are not
included. EOS scenario-derived material is from EOS-Bench, Q. Yin et al.,
“EOS-Bench: A Comprehensive Benchmark for Earth Observation Satellite
Scheduling,” 2026, arXiv:2604.25782. The EOS-Bench repository identifies its
scenario data as CC BY 4.0 and states that third-party materials retain their
own terms.

This directory and the R61 input files under `review_20261221/inputs/r61/` are
distributed under CC BY-SA 4.0 as a derived data package, with attribution and
changes identified. The source-code terms are separate and remain governed by
the repository notice. No raw WetLinks measurements are redistributed here.
License: https://creativecommons.org/licenses/by-sa/4.0/ .
