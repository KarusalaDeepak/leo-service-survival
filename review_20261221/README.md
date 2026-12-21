# Paper 4 code and result update (2026-12-21)

This directory is a code-and-results companion to the Paper 4 manuscript. It
adds the current E1/E2 outputs, matched controller controls, forecast-quality
diagnostic, setup-cost sensitivity, and aggregate L2D2/LENS context results to
the earlier `review_20261213` package in this repository.

## Scope and contents

- `scripts/` contains the updated experiment runners and the controller and
  geometry modules they use. `support/frozen_r61/scripts/` contains the
  public-reservation helper. `src/` contains the geometry parser used by the
  orbital bridge.
- `results/` contains metrics, protocols, manifests, aggregate summaries,
  controller outcomes, and the complete R61 run-level simulation package. It
  does not include raw WetLinks, L2D2 or LENS data,
  session-level LENS records, raw TLEs, manuscripts, reviewer correspondence,
  or private files. External source data must be acquired separately and used
  under its provider's terms.
- The synthetic controller outputs are paired simulation results, not
  operational EO measurements. The WetLinks-to-contact assignment is
  asynchronous; it is not a same-pass spacecraft RF validation.
- L2D2 is included only as receiver-signal context. Its records do not supply
  service-ending causes or mission-linked requests, scheduler actions and
  ground receipts. The LENS files are aggregate transfer summaries only.

## Reproduction

Use this directory as an overlay on the repository's `review_20261213`
release: place the files under `scripts/`, `src/` and `support/` at the same
relative paths, then follow the December reproduction instructions in
`review_20261213/DECEMBER_REPRODUCTION.md`. The runners require the frozen
public prediction derivative and generated contact inputs identified in that
protocol. Source measurements are not redistributed here. Re-running an
experiment writes a new result directory; do not overwrite the frozen result
files in this update.

The `results/` CSV and JSON files are the frozen outputs used in the manuscript
and supplement. The R61 folder includes its exact workload inputs, all 1,680
run records, simulated action/receipt traces, validation certificates, and
input/source provenance. See its README for the license and rerun command.
These outputs are not independent campaign replicates; see each protocol and
manifest for the paired design and evidence limits.
