# L2D2 elevation pilot

This exploratory pilot describes how direct receiver E_b/N_0 and signal-level measurements vary across 10-degree elevation bins. Rows are first averaged within pass and bin, then within station-satellite link; 95% intervals resample the observed links, not individual timestamps. The pilot is a plausibility check for signal-versus-elevation structure only. It does not measure service termination, weather or handover causes, EO delivery, or SPACE hazard coefficients.

Reproduce with `python run_l2d2_elevation_pilot.py --data-dir <L2D2/SatelliteLinkData> --out-dir <output-dir>`. The script also regenerates the figure directly from its output table using Matplotlib; no manuscript files are required. Source: https://github.com/ConnectedSystemsLab/L2D2 (commit 8f8307cf715a0ae743276487c9b5ed965c447e02).
