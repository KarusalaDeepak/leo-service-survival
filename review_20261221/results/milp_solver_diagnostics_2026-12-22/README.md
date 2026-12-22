# Finite-slot MILP solver diagnostics

This diagnostic rerun covers the same 320 generated workload/assignment cases
as the refreshed ten-configuration orbital experiment: ten configurations,
eight workload seeds, and four episode-assignment seeds. It reruns only the
finite-slot MILP arm and records each individual solve.

## Results

- All 320 case-level completion and delivered-byte outcomes exactly match the
  archived refreshed-orbit primary run ledger.
- 296,515 solver invocations returned HiGHS status 0 with an incumbent.
- Every invocation used a 1-second time limit, a 1,000-node limit, and a
  requested relative MIP gap of zero.
- Median reported MIP gap was zero; maximum was `7.637491e-07`.
- `per_run_diagnostics.csv` records per-case solver counts, status counts,
  limits, objective ranges, and gap summaries.
- `solver_invocations.jsonl.gz` records status, incumbent, objective,
  dual bound, MIP gap, node count, solve/build time, and model size for every
  individual invocation.
- `outcome_reproduction_check.csv` records the exact outcome-match check.
- `manifest.json` records the diagnostic scope and input/output checksums.

## Reproduction

From the Paper 4 implementation root, with the frozen R61 support files and
the same dependencies installed:

```sh
python scripts/audit_milp_solver_diagnostics.py
```

The script refuses to overwrite an existing result directory. The diagnostic
does not create independent workload or mission evidence. Status 0 and the
reported gap certify only the finite-slot model under its declared
discretization and assumptions; they do not establish a continuous-time or
global optimum.
