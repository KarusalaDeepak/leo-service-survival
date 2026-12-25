# Continuous-curve and alarm-delay corrections

The December 25 correction separates forecast grid width from the simulated
alarm delay and makes the interpolation control continuous from `(0, 1)`.
It does not refit forecasts, change endpoints, or introduce new observations.

## Semantics

- `expected_service_controls.py` is shared by immediate and rolling dispatch.
  Linear interpolation starts at survival one at time zero, connects the
  sampled knots, and retains a constant tail. Step curves retain the original
  right-continuous convention.
- No-alarm conditioning uses the configured execution alarm delay, not the
  forecast grid width. The grid sweeps hold that delay at 300 seconds.
- Expected service is integrated at all curve knots, conditioning-cap
  crossings, and residual-service shifted knots. Linear pieces use exact
  trapezoids; step pieces use exact rectangles.
- The historical frozen R59/R61 implementation is not edited. Historical
  result folders remain available for provenance; they must not be substituted
  for corrected interpolation, grid, or alarm-sensitivity outputs.

## Reproduce

From the repository root, using the documented Python environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest review_20261221/tests -q
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-corrected --job prepare
cd /tmp/leo-corrected
python scripts/run_space_measured_bridge.py
python scripts/run_corrected_controls.py probe --workers 4
python scripts/run_corrected_controls.py bridge --workers 4
python scripts/run_corrected_controls.py grid --workers 4
python scripts/run_corrected_controls.py primary --workers 4
python scripts/run_corrected_controls.py alarm --workers 4
```

Use a new scratch directory. Each correction runner refuses to replace an
existing output. The five jobs contain 640, 224, 2,688, 960 and 480 executions,
respectively (4,992 total). The protocol is written before each rerun and
identifies the executed scoring sources. These are exploratory corrections
on reused workloads and episodes, not new independent evidence.

After all jobs, run the validator from the checkout:

```sh
python review_20261221/scripts/summarize_corrected_controls.py /tmp/leo-corrected
```

It checks counts, unique case keys, finite outcomes, source hashes, and exact
agreement of the primary scientific fields/action hashes with the original
300-second primary experiment. It also checks that non-linear immediate-probe
arms are unchanged. Timing is excluded from cross-host equality checks.

The regression tests include analytic integrals, first-boundary continuity,
independent alarm/grid parameters, and dense numerical quadrature comparisons.
Raw provider data and manuscript/LaTeX files are not included in this update.
