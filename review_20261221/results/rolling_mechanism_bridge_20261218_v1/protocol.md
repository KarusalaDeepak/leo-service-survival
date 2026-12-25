# Rolling-controller mechanism bridge protocol

Frozen before execution: 2026-12-18 04:09:52 UTC.

## Question

Do the chunk-cap and score-grid effects observed in the separate immediate-dispatch probe also appear under the paper's rolling controller, when evaluated on the same 32 anchor workload/assignment pairs?

## Paired design

- Anchor configuration; workload IDs 7201--7208 crossed with assignment IDs 7201--7204.
- Same requests, contact geometry, episode assignments, hidden event realizations, reservations, setup overhead, causal reclamation, and rolling guards within each pair.
- Seven arms: geometry rolling reference; geometry with a 300 s maximum chunk; SPACE curve with 300 s step scoring; SPACE curve reinterpreted on a 600 s grid; SPACE curve with linear interpolation between its 300 s knots; measured frozen curve with 300 s step scoring; and measured frozen curve with linear interpolation.
- Geometry-only arms do not consult the assigned forecast. Forecast arms see only the assigned curve for the contact currently open, as in the frozen rolling engine.
- The 600 s arm uses the SPACE survival values at 600, 1200, ... seconds, with the first scoring boundary at 600 s. The linear arms interpolate between consecutive 300 s forecast values; they do not add measurement resolution.

## Outcomes and comparisons

Record total and high-priority completed requests, total and high-priority delivered-byte percentages, action counts, and first-action chunk durations. Report paired point differences and percentile intervals from 50,000 paired resamples of the 32 workload/assignment pairs. This is an exploratory mechanism bridge, not a fresh independent dataset or confirmatory field validation. No equivalence claim will be made.

## Interpretation rules

1. Compare SPACE 300 s step with geometry and geometry-cap-300 to assess whether the immediate-probe pattern is also present in the rolling controller.
2. Compare SPACE 300 s step with SPACE 600 s step and SPACE linear to assess sensitivity to grid placement/interpolation.
3. Compare measured step and measured linear with geometry to assess whether interpolation changes the measured-forecast decision result.
4. Preserve all outcomes, including null or adverse results; do not tune parameters on these 32 pairs.

## Scope

The assigned WetLinks service episodes and generated orbital contacts are asynchronous. These runs test simulator/controller behavior only; they do not measure EO spacecraft-to-ground RF performance.

## Provenance note

The containing author workspace is not a Git repository. This timestamped protocol is therefore a local pre-run record, not a Git commit or registered preregistration.
