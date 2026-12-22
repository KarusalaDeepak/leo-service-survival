# Orbital-contact and forecast-sensitivity experiments

**Current December update:** see [DECEMBER_REPRODUCTION.md](DECEMBER_REPRODUCTION.md)
for the exact timestamped orbital rerun, three-date fixed-demand extension,
twenty-assignment replication, mathematical checks and a single reproduction
command. The following original package description refers to the retained
November experiment, not the newer December result folders.

This package adds controlled experiments to **Auditing Service-Duration Forecasts for Earth-Observation Downlink Decisions in LEO Networks**. It contains author-written code, tests, frozen calibration parameters, generated orbital-contact inputs and aggregate results. It contains no manuscript, raw network measurements, operational EO records or reviewer correspondence.

## Evidence boundary

The short-horizon follow-up adds frozen forecast diagnostics at 5, 10, 15,
20, 30 and 60 minutes, and checks the first differing action against the
remaining orbital contact. Run `python scripts/review_horizon_followup.py`
after generating the primary traces. The `horizon_followup` result folder
contains the exact scores, first-action feasibility and orbital provenance.
This is a post-review analysis of unchanged predictions and logs, not a new
independent test or a retuned controller. Budget EDF already supplies the
same link filter used by the rolling arms; it is not missing from the baseline set.
The archive's source record is dated November 6, 2026; its original TLE
download timestamp was not retained. Generated contacts are bundled; the
raw TLE snapshot is not redistributed in this code-only package.

### Boundary-test index

The focused event/ACK/alarm boundary suite is indexed in
[`support/frozen_r61/BOUNDARY_TESTS.md`](support/frozen_r61/BOUNDARY_TESTS.md).
It covers completion at planned finish, forecast-bin boundary acknowledgements,
partial acknowledgements followed by alarms, alarms during residual service,
and contact loss before replanning. Run the documented command from the
repository root. These are simulator software checks, not field validation.

- 2,560 primary policy runs: ten settings, eight generated workloads, four assignments and eight controllers.
- 864 additional acknowledgement-delay, residual-service and service-world runs.
- One orbital day, hypothetical stations and a declared midpoint link filter. These are not measured EO RF links.
- The same 208 complete-outcome Internet-service episodes are reused. Runs are not independent campaigns.
- The matched forecast comparison is rolling isotonic versus rolling nominal/recent-rate, not geometry-only EDF versus a differently informed controller.
- The primary anchor does **not** establish added forecast value across the four declared outcomes. Better completion than EDF also comes with lower total delivered bytes.

## Reproduce the new experiments

Run from this directory in a full checkout of the repository. Tested with Python 3.11, NumPy 1.24.3, pandas 2.0.3, SciPy 1.11.1 and scikit-learn 1.3.0; also install matplotlib, threadpoolctl, skyfield and pytest. Skyfield is needed only to regenerate orbital opportunities; the generated contact table is included.

The already-public prediction derivative is pinned to repository commit `10102a66457aaa9e8c6f5d95cba2e6adc497a22f`, at `results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz`. Its SHA-256 is `7a21c54e059da3f2376a9b96113fa735a8173b3f09c7167e1dbfb678f0ef2c21`. Do not replace it with newly fitted predictions.

```sh
mkdir -p support/frozen_r61/results/reviewer_prediction_release
cp ../results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz support/frozen_r61/results/reviewer_prediction_release/
python scripts/rebuild_review_predictions.py --public-predictions ../results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz --output support/frozen_r61/results/r59_calibration/validated/evaluation_predictions.csv.gz
python -m pytest -q tests/test_review_experiments.py
python scripts/run_review_forecast_diagnostics.py
python scripts/run_review_geometry.py primary --workers 4
python scripts/run_review_geometry.py sensitivity --workers 2
python scripts/summarize_review_experiments.py
python scripts/run_review_resources.py
```

Reconstruction checks the exact decompressed prediction-table hash. Its probabilities match the executed input exactly; gzip header filenames can change compressed-file hashes. No hazard model or calibrator is refitted. Existing experiment output folders are deliberately not overwritten; use a fresh checkout or retain previous outputs outside the active run directories.

The contact table is generated from an archived CelesTrak element set, not uploaded measurement data. The protocol records the source TLE hash and all geometry/budget settings. Regeneration from orbital elements requires that exact archived input, obtained separately. Current elements will not reproduce the same day. The supplied generated contacts suffice to reproduce policy comparisons.

## Statistical analysis and validation

The primary anchor has eight workload labels crossed with four assignment labels. The bootstrap resamples those axes separately, preserving policy pairs. Each focal comparator has a separate four-outcome Bonferroni family. Other intervals are exploratory and pointwise. They do not quantify variation across missions, operators or independent telemetry campaigns.

Every run checks satellite/station exclusion, timing, acknowledged bytes and received-by-deadline outcomes. Physical reception and delayed controller knowledge are separate events. The slot MILP is a bounded, public-information, finite-grid comparator; its first-action feasibility is independently checked. An initial failed preflight was excluded and the implementation was corrected before the final batch; no workload or forecast setting was tuned to the batch results.

The action summaries distinguish changed chunk duration, job, contact and time. They do not assign causal credit to each later action after controller histories diverge. Host memory and timing probes are not flight-hardware or single-decision latency measurements.

## Scope of the recovered controller code

`support/frozen_r61` contains the recovered core controller and dependencies, including the original rolling runner and validation routines. The new orbital benchmark does not need EOS-Bench scenario files. Reproducing the older fixed-acquisition experiments requires separately obtained source scenarios and their saved acquisition/relay scaffold; these rows are not redistributed. The later historical prior/risk-score variant executors are not part of this release. Existing historical results are not relabeled as newly reproduced experiments.

## Data attribution and rights

The separately downloaded prediction derivative is based on D. Laniewski et al., “WetLinks: A Large-Scale Longitudinal Starlink Dataset with Contiguous Weather Data,” TMA 2024, DOI `10.23919/TMA62044.2024.10558998`. It is published under CC BY-SA 4.0; retain the attribution and modification notice in the repository's `results/reviewer_prediction_release/README.md`. The supplied probability-map and coefficient artifacts are development-derived calibration parameters; reconstructed prediction outputs retain the derivative's CC BY-SA 4.0 terms. This does not relicense the author's source code; see `support/frozen_r61/NOTICE.md`.

`PACKAGE_MANIFEST.json` records the allowlisted files and input hashes. No raw telemetry, manuscript or private correspondence is needed to inspect the new code and aggregate outcomes.
