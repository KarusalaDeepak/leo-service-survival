# Terminal-holdout input portability verification

The executor now identifies the two frozen WetLinks tables by SHA-256 before
fitting, rather than assuming one provider spelling of Osnabrueck. The original
two provenance hash fields remain unchanged. Unexpected, duplicate, missing or
extra inputs are rejected; the scientific model, splits and selection are unchanged.

The full terminal-held-out verification was rerun using `analysis_data_Osnabrueck.csv`,
the filename previously accepted by the wrapper but rejected by the executor.
All 24 development-selection rows and all six terminal/model metric rows match
the published reference tables. No raw measurements or episode records are included.

Reproduce from the repository root:

```sh
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-terminal-new \
  --job terminal --wetlinks /path/to/Preprocessed_Data
python -m pytest -q review_20261221/tests
```

The release suite passed 48 tests. Five new regression cases cover three provider
spellings, changed input bytes and a duplicate source. A fontTools dependency
deprecation warning is unrelated to model fitting or the verification results.
