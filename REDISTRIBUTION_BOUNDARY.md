# Redistribution boundary

Current public-release boundary: the repository is publicly readable. The R61 derived-data package under `review_20261221/results/r61_rolling_repeat/` includes exact generated workload inputs, run-level simulated action/receipt traces, validation records, and checksums. Its README provides upstream attribution and CC BY-SA 4.0 terms. It contains no raw WetLinks measurement tables. Other records remain subject to the exclusions and input-specific terms below. Public visibility grants no new source-code licence; NOTICE.md remains authoritative.

This version 1.3.1 repository is an allowlisted, redistribution-safe reviewer
package. It retains the verified v1.3.0 empirical core and adds current R3
documentation and aggregate diagnostic provenance. It is not a copy of the
complete private working tree.

The local unpublished R5 update additionally includes author-written parameter
audit code, an explicit aggregate-only `results/parameter_revision_r5/` export,
and the exact empirical-source snapshot needed to verify unchanged historical
prediction provenance. It excludes the new measured episode predictions,
generated training/validation examples, EOS task/action rows and source scenarios.
This does not alter repository visibility, source rights or data licences.

## Included

- December 25 supplement closure: authenticated R59 saved prediction/calendar
  and statistical derivatives under CC BY-SA 4.0 (attribution in
  `review_20261221/inputs/r59_validated/README.md`), author-generated fitted
  parameter/aggregate result tables, and 784 synthetic same-site contact
  elevation profiles. These are explicit derivative exceptions, not raw
  WetLinks measurements, original Paper 1 geometry records, or RF telemetry.
  The separately acquired Paper 1 source archive and raw provider inputs are
  not included; acquisition and reproduction are documented in
  `review_20261221/SUPPLEMENT_REPRODUCTION.md`.

- Author-written software, tests, configurations, protocol documents, schemas,
  and aggregate summaries.
- The separately identified WetLinks reviewer prediction derivative under CC
  BY-SA 4.0; it does not contain the upstream measurement tables.
- Aggregate RACS benchmark, scheduler-release, and EOS-Bench transfer summaries
  that contain no source scenario rows, task identifiers, or saved schedules.
- Aggregate scheduler-to-path bridge status and hashes; task-level handoff
  tables are excluded.
- R61 rolling-policy simulation records, exact workload inputs and validation
  certificates, licensed as a derived-data package under CC BY-SA 4.0.
- A deterministic `FAKE_DRIVER_TEST` rehearsal regenerated with package-relative
  paths and fresh hashes/signatures. It is software evidence, not field evidence.

## Excluded

- All row-level outputs from `results/eos_mechanism_ablation_v3/` and
  `results/racs_eos_transfer_integration_v1/`. They depend on EOS-Bench source
  scenarios with a separate data license; those unrelated outputs remain
  excluded. The R61 EOS-Bench-derived input/output package is the separately
  attributed CC BY-SA 4.0 exception described above.
- Raw WetLinks measurements and all row-level datasets or derived row-level
  copies without explicit release clearance, including Palo Alto, COMMECT,
  LENS, OneWeb, NUWiNS, SatInView, NEXASPHERE, FjordLink, SPOT5, and Paper 1
  geometry rows. The licensed WetLinks reviewer derivative and derived R61
  simulation package are stated exceptions.
- Private `results/`, `data/`, `upstream/`, `simulation/`, manuscript-run,
  completion-run, archive, cache, and local build directories.
- Local execution manifests that contained machine-specific absolute paths.
- Third-party ns-3, 5G-LENA, and ns-3-NTN source trees and generated traces.

These exclusions preserve the private evidence tree without silently granting
redistribution rights. The R61 files are synthetic run records and permitted
derived inputs; they do not grant access to restricted source measurements.

## Source acquisition

Obtain third-party inputs directly from their authoritative sources and retain
their licenses, citations, acquisition timestamps, and hashes:

- WetLinks: DOI `10.23919/TMA62044.2024.10558998` (source identifies CC BY-SA
  4.0).
- Palo Alto Starlink record: DOI `10.5281/zenodo.14987305`; verify the record's
  current redistribution terms before use.
- COMMECT: DOI `10.5281/zenodo.14620779`; inspect the downloaded archive and
  current Zenodo terms before redistribution.
- LENS-derived artifact: DOI `10.5281/zenodo.15331299`; verify the full
  provenance and redistribution chain.
- LENS OneWeb Iowa: DOI `10.5281/zenodo.15786332` (source documentation states
  CC BY-SA 4.0).
- NUWiNS, FjordLink, and SPOT5: acquire from the cited project/publisher records
  and retain their stated CC BY obligations and modification notices.
- SatInView and EOS-Bench: obtain from the authors' repositories; do not
  redistribute acquired or derived row-level material unless the authors grant
  explicit permission.
- NEXASPHERE Athens: keep private until its reuse terms are resolved.
- ns-3 and related modules: obtain the pinned upstream sources and comply with
  every component's GPL and notice obligations.

After lawful acquisition, use the code paths documented in `scripts/` and the
manuscript's protocol. A valid reproduction must preserve the manuscript's
development/calibration/test separation and must not relabel repeated rows,
days, or sessions as independent acquisition families.

## Public-release condition

The repository is public. Public visibility does not grant a new source-code
licence; directory-specific third-party and derived-data terms remain in force.
