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

For the corrected continuous-interpolation, score-grid and alarm-delay controls,
use [CURVE_CORRECTIONS.md](CURVE_CORRECTIONS.md). It distinguishes the corrected
reruns from retained historical archives and gives their validation command.

For the additional S5/S14/S16/S21 executors, R59 authenticated derivatives,
standalone L2D2 plotting and benchmark provenance, see
[SUPPLEMENT_REPRODUCTION.md](SUPPLEMENT_REPRODUCTION.md).

From the repository root, use the December Python environment (including
pytest) and a new output path outside the checkout:

    python review_20261221/scripts/verify_release.py /tmp/leo-replay --workers 4

The runner overlays scripts, src, support and inputs on a scratch copy of
review_20261213, reconstructs the frozen predictions, runs the tests,
and compares E1, E5 and all 960 primary E2 runs with the published tables.
It checks action hashes, outcomes and anchor intervals, excluding wall time.
The frozen scheduler and its duration-candidate helper must be used together.
For the optional OneWeb metrics check append `--oneweb /path/to/202501`
using the extracted January archive (Zenodo 15786348, ping and aim
subdirectories). Without it only the OneWeb CLI imports are checked.
The reduced model is loaded as published, not retrained.

The 3,095 derived contact profiles use the December 13 CelesTrak geometry;
the bridge checks the profile and contact file hashes before replay. This
reproduces the analysis from generated profiles, not the original TLE fetch.
The calendar contains only episode identifiers and recorded UTC days for
the 821 evaluation episodes. This date-only derivative of D. Laniewski et al.,
WetLinks (TMA 2024, DOI 10.23919/TMA62044.2024.10558998), is distributed
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See results/reviewer_prediction_release/README.md at the repository root
for attribution. Raw measurements are not bundled.

The `results/` CSV and JSON files are the frozen outputs used in the manuscript
and supplement. The R61 folder includes its exact workload inputs, all 1,680
run records, simulated action/receipt traces, validation certificates, and
input/source provenance. See its README for the license and rerun command.
These outputs are not independent campaign replicates; see each protocol and
manifest for the paired design and evidence limits.
