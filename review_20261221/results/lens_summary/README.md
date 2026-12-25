# Exploratory four-site LENS transfer check

Run directly from the repository root with its Python dependencies and the
system `tar`/Zstandard tools available. No prepared overlay is required:

```sh
python review_20261221/scripts/run_lens_multiregion_external_check.py \
  --data /path/to/public_measurement_subset \
  --output /tmp/leo-lens-new-run \
  --verify-against review_20261221/results/lens_summary
```

The output directory must not already exist. The script locates the public
adapter and frozen model within the checkout; `--model` can override the model
path, but verification rejects a different model hash. The input directory
must contain the four site subdirectories named in `protocol.json`, each with
its one pinned ping archive. Acquire these archives separately from the LENS
provider; they are not distributed here. Input archive hashes are checked
before parsing, and all 20 site/horizon metric rows and eligibility/event
counts are compared against this directory. A successful run writes
`verification.json`. Missing probe timestamps are linearly interpolated
between received sequence timestamps, not generated on a fixed 10-ms clock.

The script uses the locally held public LENS ping archives.
`protocol.json` records source-archive hashes,
the frozen seven-input model hash, endpoint, and the retrospective scope.
`manifest.json` binds the final code, protocol, and model hashes.

The endpoint matches the WetLinks same-limit persistence rule: the same RTT
or loss limit must be exceeded in both adjacent five-minute bins. Sequence
rollover and packet totals are audited; replies that arrive out of order are
retained. The input is ping telemetry from four sites, not synchronized
spacecraft RF, weather, EO requests, scheduler actions, or ground receipts.
It does not validate the full sixteen-input model or physical SPACE hazards.

The result is adverse and descriptive: 117 eligible sessions include 15
persistent endpoint events by 60 minutes; mean predicted survival is 0.992
versus observed survival 0.872 (Brier 0.126). The sessions are clustered and
were previously inspected, so no campaign-level confidence interval or
confirmatory generalization claim is made.

Outputs: `session_audit.csv` (all 167 files and exclusions),
`five_minute_bins.csv.gz`, `eligible_session_episodes.csv`,
`site_metrics.csv`, `protocol.json`, and `manifest.json`.
