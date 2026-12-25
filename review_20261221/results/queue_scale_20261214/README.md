# Queue-size scalability audit

This post-review benchmark measures host-side simulator runtime and process
high-water memory for 25, 50, 100, 200, and 400 generated EO requests. It
compares link-eligible EDF, nominal-service rolling, and individualized-isotonic
rolling over five matched generated workload/service-episode assignments.

The test uses the pinned orbital contacts and frozen service-episode prediction
pool. It is a controlled simulation, not an independent campaign, an EO RF
measurement, or an onboard timing result. Per-satellite offered volume is held
approximately fixed as request count changes, so this tests queue-size cost,
not growth under a fixed per-request arrival rate. Reported process memory
includes Python and imported libraries.

## Files

- `../../scripts/run_request_scale_benchmark.py`: experiment driver.
- `runs.csv`: per-seed runtime and simulated outcome records.
- `summary.csv`: median/range runtime and descriptive outcomes.
- `process_peak_memory.csv`: high-water resident memory for each isolated run.
- `protocol.json`: workload, seeds, host, caveats, and source/data checksums.

## Reproduction

Use a clean Paper 4 code checkout at pinned commit
`3df693abc552b83d7ce9d2a645e2f356d57654af`. Copy
`run_request_scale_benchmark.py` into its `code/implementation/scripts/`
directory, ensure the Python dependencies used by that checkout are installed,
and confirm that `code/implementation/results/queue_scale_20261214/` does not
already exist before running:

```sh
python scripts/run_request_scale_benchmark.py
```

The script writes to `results/queue_scale_20261214/` and intentionally refuses
to overwrite an existing results directory. The values in the paper are from
the recorded macOS 26.7.2 arm64 host with Python 3.11.5.
