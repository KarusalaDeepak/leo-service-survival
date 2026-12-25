# Rolling score-grid and shape exploration protocol

Frozen locally before execution: 2026-12-18 (Asia/Kolkata). This is an
exploratory protocol, not a preregistration and not a Git-committed plan.

## Scope and question

Test whether the SPACE-versus-geometry completion/byte pattern depends on
forecast-curve shape, discount level, or the grid at which the rolling
controller scores service. All generated orbital contacts and service episodes
remain asynchronously paired; no run is field or mission validation.

## Frozen data and paired assignments

- Reuse the 2026-12-13 generated orbital contacts and frozen prediction cohort.
- Reuse workload IDs 7201-7208 and SHA-256 assignment IDs 7201-7204.
- Keep request/scaffold, hidden outcome realization, reservation plan, event
  timing, setup overhead, controller, guards, and other simulator settings
  unchanged within a matched pair.
- Replicate the six SPACE score grids (150, 300, 450, 600, 900, 1200 s) in all
  ten workload settings. Run curve-shape, shuffled-profile, and dose arms only
  in the anchor setting.

## Arms and definitions

1. Geometry baseline and 300-s geometry chunk-cap control.
2. SPACE assumed-hazard curve resampled from its stored 15-s orbital hazard
   path to each score grid; first scoring boundary equals the grid step.
3. SPACE curve-assignment shuffle within the same site, elevation mask, and
   150-s contact-duration band, using a fixed seed. This breaks the specific
   contact-to-profile pairing while approximately preserving duration strata.
4. Smooth exponential and linear curves, each calibrated on the 3,095-contact
   duration distribution to SPACE's 24.4% mean per-contact EUST reduction under
   the 300-s convention. At 600 s the same fitted curve parameters are
   resampled, so the achieved EUST reduction is allowed to differ by grid.
5. Exponential score-discount dose levels 0%, 10%, 24.4%, and 40%. Here the
   dose is the reduction in survival at the first scoring boundary
   (S(step)=1-dose), not a claim of the same integrated EUST reduction. This
   definition is used at both 300-s and 600-s grids.
6. Action decomposition for geometry, 300-s geometry cap, SPACE 300-s,
   SPACE 600-s, and the matched smooth exponential/linear 300-s arms.

## Outcomes and reporting

Record total/high-priority completed requests and delivered-byte percentages.
For the anchor decomposition, record each action's job, contact, start, and
chunk; derive requests started/finished, chunks per completed request, unique
contacts per request, and chunk-duration distributions. Report pointwise
paired percentile-bootstrap intervals over the 32 workload-assignment pairs;
these are exploratory and are not simultaneous familywise intervals. No
equivalence claim or confirmatory significance claim will be made.

## Interpretation limits

The curve-shape and dose families are controlled score inputs, not fitted
service models. Grid resampling uses the recorded SPACE geometry-derived
hazard profiles. Reusing the same cohort/workloads does not create independent
campaign evidence. Findings describe this controller and simulator only.
