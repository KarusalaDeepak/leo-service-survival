# Portable LENS reproduction verified on 25 December 2026

The corrected runner executed directly from the repository checkout, without
a prepared workspace overlay. The four provider archives and frozen seven-input
model matched the original protocol hashes. All 167 sessions were processed;
117 were eligible, with 15 events by 60 minutes. All 20 site/horizon rows,
including probabilities, Brier scores and AUCs, matched the published values.
The regenerated `site_metrics.csv` is byte-identical to the original.

`verification.json` binds the executed runner and adapter hashes and records
the comparisons. `protocol.json` identifies source hashes without publishing
raw measurements. `manifest.json` records the aggregate coverage and frozen
model identity. The numerical preprocessing and model were not changed.

The 43-test release suite passed, including CLI invocation from an unrelated
working directory and public adapter/model resolution. A third-party fontTools
deprecation warning does not affect the scientific comparisons.

See `../lens_summary/README.md` for the reproduction command. Session-level
records, bins, raw provider archives, manuscripts and LaTeX are excluded.
