# Exact December orbital experiments

This update preserves the older November results and adds the December 13
orbital-input rerun used in the current manuscript. It contains generated
contacts, simulated request/action/receipt records, author code, tests, source
provenance, frozen auxiliary-model coefficients and aggregate results. It
contains no manuscript, private correspondence, raw network telemetry or raw
TLE response.

## Contents and evidence boundaries

- `results/orbit_refresh_20261213`: 2,560 primary and 864 sensitivity runs,
  their action/ACK histories, the precise generated contact table, satellite
  identifiers, configuration and input checksums.
- `results/orbit_refresh_analysis_20261213`: exact tabulation, first-action
  checks and paired contrasts for that rerun.
- `results/review_robustness_20261213`: 3,200 additional runs across five
  fixed-demand panels. Eight unchanged workloads are crossed with twenty
  assignments; three orbital dates use four stations, and December 13 also
  uses two/eight stations. There is no demand rescaling in these panels.
  Of these executions, 128 repeat the original anchor cases as consistency
  checks; 3,072 use additional policy cases.
- `results/review_math_audit_20261213`: the inactive upper-hazard-cap audit.
- `results/athens_common_input_transfer_20261213` and
  `results/lens_br_u1_transfer_20261213`: auxiliary seven-input model and
  aggregate exploratory checks. Their very few events do not validate the
  original sixteen-input model or operational EO delivery.

The 383-episode later evaluation cohort includes 380 episodes in calendar
weeks 09–10 and three merged from partial week 11. Analysis-block labels are
not strict calendar-week membership. Assignment indices identify rows of the
already-public WetLinks prediction derivative, not newly released telemetry.
The same 208 known-outcome episodes are reused: more runs or orbital dates do
not create more service campaigns.

Legacy serialized fields named `expected_bytes` denote the planner's projected
service credit, not an empirically calibrated expectation of acknowledged
bytes. They are retained for compatibility with frozen action records.
Actual receipt and ACK times/amounts are separate execution outputs.

## Reproduce without new downloads or fitting

Use the environment and public-prediction reconstruction instructions in
`README.md` first. From this package directory, run:

```sh
python scripts/audit_review_math.py
python -m pytest -q tests/test_review_experiments.py tests/test_review_math_and_demand.py
python scripts/reproduce_december_review.py --smoke --output /tmp/p04-december-smoke-new
python scripts/reproduce_december_review.py --output /tmp/p04-december-full-new --workers 4
```

Choose output directories that do not exist. Archived results are never
overwritten. The full command runs 6,624 simulated policy evaluations using
the bundled generated contact inputs. The smoke command checks all eight
controllers against a retained anchor case: action hashes and completion
counts must match exactly, and byte percentages within absolute tolerance
1e-12 for floating summation order. The full four-arm robustness replay also
checks saved actions and delivery metrics. The one-second MILP budget can
produce host-dependent solver behavior; it is not a global optimum oracle.
Two optional author-side checks require raw orbital snapshots or the Athens
archive plus its episode-level predictions. They are explicitly skipped when
those separately obtained inputs are absent, not counted as passing tests.

The inference implementation is in `summarize_review_experiments.py`,
`summarize_orbit_refresh.py` and `summarize_review_robustness.py`. Four-outcome
families are adjusted separately within each comparator/panel; no claim of
simultaneous coverage across all panels or independent missions is made.

## Orbital-source and external-data access

The exact December TLE response remains retained by the authors and is
identified by SHA-256 and timestamped retrieval metadata. Raw response
redistribution is not asserted here. **Generated contact tables for all
three dates are bundled**, so all scheduling runs can be reproduced without
accessing a mutable orbital feed. Independently rebuilding those contacts
from orbital elements requires the exact retained source and appropriate
provider access/reuse permission. Substituting a current download is not an
exact reproduction. The older November download timestamp remains unknown;
the December provenance does not retroactively recover it.

Athens and LENS raw measurements are obtained separately from their cited
providers. The acquisition/evaluation scripts and per-file retrieval records
are included. The source WetLinks files are also required to independently
refit the auxiliary seven-input model; its exact saved coefficients are
provided for frozen scoring. These external checks are distinct from the
EO simulation and cannot supply mission-linked RF/request/receipt validation.

The existing WetLinks CC BY-SA 4.0 attribution applies to its derived
prediction/assignment/outcome artifacts; see the repository's
`results/reviewer_prediction_release/README.md`. Generated requests,
hypothetical sites and simulated action logs do not represent a real mission.
`DECEMBER_UPDATE_MANIFEST.json` pins the allowlisted update files. The earlier
package manifests retain their historical scope and are not current-update
manifests.
