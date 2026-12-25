# Supplement reproduction and benchmark provenance

This update adds the previously omitted S5/S14/S16/S21 executors and reference
summaries. It changes packaging and plotting, not model selection, endpoints,
simulator outcomes or inference rules. No manuscript or LaTeX source is included.

## Environment and independent output directories

Use the original Python 3.11 numerical environment listed in the repository,
including NumPy, pandas, SciPy, scikit-learn, matplotlib, threadpoolctl, Skyfield
and pytest. Each command below requires a **new** scratch directory. Inputs and
frozen references in the checkout are never overwritten. The driver prepares
either the current overlay or the historical scheduler, as appropriate.

From the repository root:

```sh
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-derived --job derived
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-r59 --job r59
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-queue --job queue
```

`derived` reconstructs the contact/forecast bridge, episode bootstrap,
short-horizon bootstrap, measured-site summary and same-site geometry summary.
The 784 generated same-site profiles in `inputs/same_site_contact_profiles.json`
contain modeled elevation histories, not raw TLEs or RF observations. They were
generated with the archived December 13 TLE (SHA-256
`a77ded0c816e7037b500652552fb74ad2b5138050b53305ab258b8bccd635198`).
Use `run_same_site_space_geometry.py --tle ... --export-profiles ...` to regenerate
them from that separately acquired exact input. Current TLEs are not equivalent.

`r59` verifies the original manifest, statistical code and three saved input
derivatives before regenerating seven diagnostic tables. The authenticated
manifest is historical: its figure hashes describe the original rendering;
new plot timestamps are not scientific equality targets. This is diagnostics
reproduction, not a raw-data refit or a new metadata validation.

`queue` deliberately uses the frozen `review_20261213` scheduler, without the
December 21 controller overlay. It checks all 75 completion/byte records.
New timing and RSS values are host/load dependent and are not expected to equal
the historical S16 measurements. The original snapshot is now included in
`results/queue_scale_20261214/` with its dependency/input hashes.

## Raw-data refits (provider data acquired separately)

For S22's frozen LENS check, use the direct command in
[the LENS reproduction guide](results/lens_summary/README.md). It resolves
public dependencies without an overlay, verifies the four provider archives
and frozen model by hash, and compares every site/horizon metric. Raw and
session-level outputs remain local; only aggregate verification is published.

```sh
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-learned --job learned --wetlinks /path/to/Preprocessed_Data
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-stability --job stability --wetlinks /path/to/Preprocessed_Data
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-qos --job qos --wetlinks /path/to/Preprocessed_Data
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-terminal --job terminal --wetlinks /path/to/Preprocessed_Data
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-l2d2 --job l2d2 --l2d2 /path/to/L2D2/SatelliteLinkData
```

The two WetLinks source tables are checked by content hash, allowing the
provider's alternative spelling of Osnabrueck in the filename. Obtain them
from the WetLinks source cited in the repository. No raw measurements are
included. The L2D2 command requires the 16 public X-band metadata archives
from ConnectedSystemsLab/L2D2 at
`8f8307cf715a0ae743276487c9b5ed965c447e02`. The plot is now generated directly
with Matplotlib, independent of LaTeX, Gnuplot or a manuscript tree. Station/link
counts in its protocol are computed from the aligned data.

## Historical physical-hazard scenario grid

The necessary source archive is reproducible from the authors' public Paper 1
repository; no private archive or manuscript is needed:

```sh
git clone https://github.com/KarusalaDeepak/leo-satellite-visibility-survival-analysis.git /tmp/leo-space-source
git -C /tmp/leo-space-source archive --format=zip --output=/tmp/space-943efb2.zip 943efb20283509ad2d4be5b2ed4ecfc950d85b4d
python review_20261221/scripts/verify_supplement_closure.py /tmp/leo-space-grid --job space --space-archive /tmp/space-943efb2.zip
```

The resulting archive SHA-256 must be
`695c0d37cdf2a12ac35e4fe7a230fdae3c5233ed58bb68ab80dd9c243809be34`.
It includes the historical configuration, code and source geometry inputs.
The 27 combinations are deterministic scenario ranges, **not** learned physical
coefficients or confidence intervals. Exact retained per-contact inputs must
not be replaced by today's geometry.

## S16 timing correction

The final vectorized-scoring paragraph uses the repository-root
`results/manuscript/online_scoring_scalability.csv` and
`results/manuscript/wetlinks_model_runtime.csv` snapshot: 30.015, 34.704,
76.644 and 270.959 ms for 100/1,000/10,000/50,000 candidates; 821 episodes
and 67.5595 ms for calibrated competing-risk inference. The earlier 829-episode,
40.4-ms paragraph belonged to a different local snapshot and is superseded.
These historical host timings are distinct from the queue-size benchmark.

## Rights and evidence limits

The newly included R59 saved predictions, calendar, diagnostic and bootstrap
derivatives retain WetLinks attribution and CC BY-SA 4.0 terms; see
`inputs/r59_validated/README.md`. Aggregate model statistics and fitted
parameters are author-generated outputs. The same-site profiles are synthetic
geometry, not measurements. No raw WetLinks, L2D2, LENS or private correspondence
is published. Public visibility does not grant a new source-code licence;
`NOTICE.md` and existing directory-specific terms remain authoritative.

Every verification writes `supplement_verification.json`. Numerical comparisons
permit floating-point roundoff; only explicitly named host-timing columns are
excluded. More reruns do not create new independent measurement campaigns or
validate operational EO radio links.
