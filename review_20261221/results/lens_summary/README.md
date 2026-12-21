# Exploratory four-site LENS transfer check

Run from the implementation directory with its Python dependencies and the
system `tar`/Zstandard tools available:

```sh
python scripts/run_lens_multiregion_external_check.py
```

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
