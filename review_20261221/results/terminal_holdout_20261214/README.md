# WetLinks terminal-held-out transfer sensitivity

This post-review check fits and calibrates a censoring-aware model using one
WetLinks terminal and scores it on the other terminal, then swaps the roles.
The target terminal is excluded from fitting, calibration and focal-model
selection in each fold. The endpoint and 16 inputs match the Paper 4 service
definition.

This is a within-dataset sensitivity, not independent multi-operator or
multi-campaign validation. Only two terminals from one public acquisition
source are available, site calendars can overlap, and the results are
descriptive. It is not spacecraft-to-ground EO RF or mission-outcome evidence.

## Files

- `scripts/run_wetlinks_terminal_holdout.py`: experiment driver.
- `metrics.csv`: source-only model, Cox and Kaplan--Meier evaluation per held-out terminal.
- `development_selection.csv`: candidate configurations and source-only selection scores.
- `protocol.json`: folds, counts, input hashes and scope limits.

## Reproduction

Use the Paper 4 code checkout at pinned commit
`3df693abc552b83d7ce9d2a645e2f356d57654af`, with the public WetLinks preprocessed
tables present at the documented path. Copy the driver to
`code/implementation/scripts/` and run it in a clean checkout:

```sh
python scripts/run_wetlinks_terminal_holdout.py
```

The output path is `code/implementation/results/terminal_holdout_20261214/`;
the script refuses to overwrite an existing run.
