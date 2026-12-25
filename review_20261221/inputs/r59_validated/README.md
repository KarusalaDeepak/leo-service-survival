# Authenticated R59 saved derivatives

Derived from D. Laniewski et al., *WetLinks: A Large-Scale Longitudinal Starlink
Dataset with Contiguous Weather Data*, TMA 2024,
DOI 10.23919/TMA62044.2024.10558998. These derived predictions, calendar and
diagnostic/bootstrap tables are distributed under CC BY-SA 4.0:
https://creativecommons.org/licenses/by-sa/4.0/ .

Modifications: episode construction, prediction/calibration, date-only calendar
alignment and statistical diagnostics by the Paper 4 authors. The package
contains no raw measurement tables. This release makes the already executed
derivatives available without modifying their bytes or historical manifest.

`manifest.json` is the original pinned validation manifest. It records source
and output hashes, including historical plots not distributed here. The portable
reproducer authenticates its three required inputs and original statistical
helpers, then checks the seven included scientific reference tables. It does not
claim that raw metadata were independently regenerated from these derivatives.
