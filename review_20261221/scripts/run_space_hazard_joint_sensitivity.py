#!/usr/bin/env python3
"""Run a reproducible scenario sensitivity audit of the SPACE hazard model.

This does not estimate physical coefficients. It reconstructs the archived
two-hour geometry once, then evaluates the declared low/base/high coefficient
grid and an algebraically equivalent component-survival formulation. Because
there is no independent evidence for probability distributions over the
engineering coefficients, the uncertainty output is a deterministic scenario
envelope, not a confidence or credible interval.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import itertools
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skyfield.api import load, wgs84

HERE = Path(__file__).resolve()
IMPLEMENTATION = HERE.parents[1]
PHD_ROOT = HERE.parents[4]
DEFAULT_ARCHIVE = (
    PHD_ROOT
    / "01_Paper_Risk_Aware_Visibility"
    / "code/archive/Release/P01_Risk_Aware_Visibility_Corrected_Code_943efb2_2026-11-05.zip"
)
DEFAULT_OUT = IMPLEMENTATION / "results/space_hazard_joint_sensitivity_20261214"
GRID = {
    "ALPHA_GEO": (0.0005, 0.001, 0.002),
    "ALPHA_BEAM": (0.001, 0.002, 0.004),
    "ALPHA_RAIN": (0.003, 0.005, 0.008),
}


def _patch_visibility_to_retain_all_contact_series(path: Path) -> None:
    source = path.read_text()
    marker = "                'h_total': h_total,\n                'utility': utility\n"
    replacement = (
        "                'h_total': h_total,\n"
        "                'w_elev_deg': w_elev_deg,\n"
        "                'w_rate_deg_s': w_rate,\n"
        "                'epoch_seconds': sim_start_wall + w_times,\n"
        "                'utility': utility\n"
    )
    if source.count(marker) != 1:
        raise RuntimeError("Could not uniquely locate the archived contact-series block")
    source = source.replace(marker, replacement)
    filter_block = (
        "    if not df.empty:\n"
        "        df = df.sort_values(\"utility\", ascending=False)\n"
        "        # Filter example_windows to top 3 by utility\n"
        "        top_sats = df['satellite_id'].head(3).values\n"
        "        example_windows = {k: v for k, v in example_windows.items() if k in top_sats}\n"
    )
    if source.count(filter_block) != 1:
        raise RuntimeError("Could not uniquely locate the archived top-contact filtering block")
    source = source.replace(filter_block, "    if not df.empty:\n        df = df.sort_values(\"utility\", ascending=False)\n")
    path.write_text(source)


def _integrate_survival(hazard: np.ndarray, step_s: float) -> np.ndarray:
    cumulative = np.cumsum((hazard[:-1] + hazard[1:]) * 0.5 * step_s)
    cumulative = np.insert(cumulative, 0, 0.0)
    return np.exp(-cumulative)


def _evaluate_window(series: dict, params: dict, hazard_module, step_s: float) -> dict:
    h_geo, h_beam, h_rain = hazard_module.compute_hazard_components(
        series["w_elev_deg"], series["w_rate_deg_s"], series["epoch_seconds"], params
    )
    h_total = h_geo + h_beam + h_rain
    survival = _integrate_survival(h_total, step_s)
    # Component product is the standard independent-survival form. With
    # component survival exp(-integral hazard_k), it is exactly the same model
    # as exp(-integral sum_k hazard_k); this is an implementation-equivalence
    # audit, not an independent physical model.
    component_survivals = [_integrate_survival(h, step_s) for h in (h_geo, h_beam, h_rain)]
    product_survival = np.prod(np.vstack(component_survivals), axis=0)
    eust = float(np.trapz(survival, dx=step_s))
    instability = float(np.trapz(survival * (1.0 - survival), dx=step_s))
    duration = float(series["w_times"][-1] - series["w_times"][0])
    return {
        "eust_s": eust,
        "duration_s": duration,
        "shortfall_pct": 100.0 * (1.0 - eust / duration),
        "utility_s": eust - float(params["LAMBDA_RISK"]) * instability,
        "drop_probability": 1.0 - float(survival[-1]),
        "survival": survival,
        "product_survival": product_survival,
        "max_survival_abs_difference": float(np.max(np.abs(survival - product_survival))),
        "component_hazard_integrals_s": [
            float(np.trapz(h, dx=step_s)) for h in (h_geo, h_beam, h_rain)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if not args.source_archive.is_file():
        raise FileNotFoundError(args.source_archive)
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz  # type: ignore[attr-defined]

    with tempfile.TemporaryDirectory(prefix="space-hazard-joint-") as td:
        root = Path(td)
        with zipfile.ZipFile(args.source_archive) as bundle:
            bundle.extractall(root)
        _patch_visibility_to_retain_all_contact_series(root / "visibility.py")
        sys.path.insert(0, str(root))
        try:
            config = importlib.import_module("config")
            utilities = importlib.import_module("utils")
            visibility = importlib.import_module("visibility")
            hazard_module = importlib.import_module("hazard_model")
            stored = pd.read_csv(root / "regional_starlink_risk_aware_visibility.csv")
            first_contact = pd.to_datetime(stored["start_time_utc"], utc=True).min()
            scenario_start = first_contact - pd.to_timedelta(config.START_OFFSET_S, unit="s")
            start_epoch = float(scenario_start.timestamp())
            ts = load.timescale()
            offsets = np.arange(
                config.START_OFFSET_S,
                config.START_OFFSET_S + config.SIM_DURATION_S + config.STEP_S,
                config.STEP_S,
            )
            ts_times = ts.utc(
                scenario_start.year,
                scenario_start.month,
                scenario_start.day,
                scenario_start.hour,
                scenario_start.minute,
                scenario_start.second + offsets,
            )
            tle_lines = (root / config.TLE_CACHE_FILE).read_text().strip().splitlines()
            satellites = utilities.load_satellites(tle_lines, ts)
            ground = wgs84.latlon(config.GROUND_LAT_DEG, config.GROUND_LON_DEG)
            base_params = {
                name: getattr(config, name)
                for name in (
                    "ELEV_MIN_DEG", "MAX_GROUND_DISTANCE_KM", "MIN_VISIBLE_SECONDS",
                    "MIN_AVG_ELEV_DEG", "STEP_S", "START_OFFSET_S", "SIM_DURATION_S",
                    "ALPHA_GEO", "ALPHA_BEAM", "ALPHA_RAIN", "LAMBDA_RISK", "OMEGA_TH",
                    "ELEVATION_CLIP_MIN_DEG", "ELEVATION_CLIP_MAX_DEG",
                    "SIN_ELEVATION_FLOOR", "GEO_HAZARD_CAP_PER_S", "HANDOVER_PERIOD_S",
                    "HANDOVER_WINDOW_S", "RAIN_ELEVATION_DECAY_DEG",
                )
            }
            base_frame, all_series = visibility.compute_visibility_df(
                base_params, satellites, ts_times, ground, start_epoch
            )
            if base_frame.empty:
                raise RuntimeError("No contact windows reconstructed")
            if base_frame["satellite_id"].duplicated().any():
                raise RuntimeError("Contact IDs are not unique; refusing ambiguous series matching")
            if set(base_frame["satellite_id"].astype(str)) != set(all_series):
                raise RuntimeError(
                    f"Retained contact-series mismatch: rows={len(base_frame)}, series={len(all_series)}"
                )

            ids = list(all_series)
            base_results = {
                sid: _evaluate_window(all_series[sid], base_params, hazard_module, config.STEP_S)
                for sid in ids
            }
            base_scores = np.array([base_results[sid]["utility_s"] for sid in ids])
            beam_trigger_samples = 0
            max_sampled_angular_rate = 0.0
            for series in all_series.values():
                rate = np.abs(np.asarray(series["w_rate_deg_s"], dtype=float))
                phase = np.mod(np.asarray(series["epoch_seconds"], dtype=float), base_params["HANDOVER_PERIOD_S"])
                beam_trigger_samples += int(np.sum(
                    (phase < base_params["HANDOVER_WINDOW_S"])
                    & (rate > base_params["OMEGA_TH"])
                ))
                max_sampled_angular_rate = max(max_sampled_angular_rate, float(rate.max()))

            # Include exact declared one-at-a-time levels and the full 3x3x3 grid.
            scenario_rows: list[dict] = []
            per_window: dict[str, list[dict]] = {str(k): [] for k in all_series}
            scenarios = list(itertools.product(*(GRID[k] for k in GRID)))
            for geo, beam, rain in scenarios:
                params = dict(base_params, ALPHA_GEO=geo, ALPHA_BEAM=beam, ALPHA_RAIN=rain)
                outcomes = []
                formulation_diffs = []
                for sat_id, series in all_series.items():
                    result = _evaluate_window(series, params, hazard_module, config.STEP_S)
                    row = {
                        "satellite_id": str(sat_id),
                        "ALPHA_GEO": geo,
                        "ALPHA_BEAM": beam,
                        "ALPHA_RAIN": rain,
                        **{k: v for k, v in result.items() if k not in ("survival", "product_survival", "component_hazard_integrals_s")},
                    }
                    outcomes.append(row)
                    per_window[str(sat_id)].append(row)
                    formulation_diffs.append(result["max_survival_abs_difference"])
                frame = pd.DataFrame(outcomes)
                # Stable contact index from the same ordered mapping makes paired ranking explicit.
                current_scores = np.array([row["utility_s"] for row in outcomes])
                rank_rho = float(spearmanr(base_scores, current_scores).statistic)
                scenario_rows.append({
                    "alpha_geo": geo,
                    "alpha_beam": beam,
                    "alpha_rain": rain,
                    "contact_windows": int(len(frame)),
                    "mean_eust_s": float(frame["eust_s"].mean()),
                    "median_eust_s": float(frame["eust_s"].median()),
                    "mean_shortfall_pct": float(frame["shortfall_pct"].mean()),
                    "mean_utility_s": float(frame["utility_s"].mean()),
                    "mean_drop_probability": float(frame["drop_probability"].mean()),
                    "utility_rank_rho_vs_nominal": rank_rho,
                    "max_additive_vs_component_product_survival_abs_diff": float(max(formulation_diffs)),
                    "top_contact_changed_vs_nominal": str(ids[int(np.argmax(current_scores))])
                    != str(ids[int(np.argmax(base_scores))]),
                })
            grid_frame = pd.DataFrame(scenario_rows)
            window_frame = pd.DataFrame(row for values in per_window.values() for row in values)

            one_at_a_time_rows = []
            for factor, levels in GRID.items():
                for level in levels:
                    vals = {k: GRID[k][1] for k in GRID}
                    vals[factor] = level
                    found = grid_frame[
                        (grid_frame.alpha_geo == vals["ALPHA_GEO"])
                        & (grid_frame.alpha_beam == vals["ALPHA_BEAM"])
                        & (grid_frame.alpha_rain == vals["ALPHA_RAIN"])
                    ].iloc[0]
                    one_at_a_time_rows.append({
                        "coefficient": factor,
                        "level": level,
                        "mean_eust_s": found.mean_eust_s,
                        "mean_shortfall_pct": found.mean_shortfall_pct,
                        "mean_utility_s": found.mean_utility_s,
                        "rank_rho_vs_nominal": found.utility_rank_rho_vs_nominal,
                        "top_contact_changed": found.top_contact_changed_vs_nominal,
                    })

            marginal_rows = []
            for factor in GRID:
                for level in GRID[factor]:
                    subset = grid_frame[grid_frame[factor.lower()] == level]
                    marginal_rows.append({
                        "coefficient": factor,
                        "level": level,
                        "mean_eust_over_other_coefficients_s": float(subset.mean_eust_s.mean()),
                        "min_eust_over_other_coefficients_s": float(subset.mean_eust_s.min()),
                        "max_eust_over_other_coefficients_s": float(subset.mean_eust_s.max()),
                        "mean_shortfall_over_other_coefficients_pct": float(subset.mean_shortfall_pct.mean()),
                    })

            envelope = window_frame.groupby("satellite_id").agg(
                eust_min_s=("eust_s", "min"), eust_max_s=("eust_s", "max"),
                utility_min_s=("utility_s", "min"), utility_max_s=("utility_s", "max"),
                drop_min=("drop_probability", "min"), drop_max=("drop_probability", "max"),
            ).reset_index()
            envelope["eust_scenario_width_s"] = envelope.eust_max_s - envelope.eust_min_s
            envelope["utility_scenario_width_s"] = envelope.utility_max_s - envelope.utility_min_s

            nominal = grid_frame[
                (grid_frame.alpha_geo == GRID["ALPHA_GEO"][1])
                & (grid_frame.alpha_beam == GRID["ALPHA_BEAM"][1])
                & (grid_frame.alpha_rain == GRID["ALPHA_RAIN"][1])
            ].iloc[0]
            summary = {
                "scope": "deterministic scenario sensitivity, not physical coefficient estimation",
                "source_archive": args.source_archive.name,
                "source_archive_sha256": hashlib.sha256(args.source_archive.read_bytes()).hexdigest(),
                "reconstructed_scenario_start_utc": scenario_start.isoformat(),
                "site_latitude_deg": float(config.GROUND_LAT_DEG),
                "site_longitude_deg": float(config.GROUND_LON_DEG),
                "duration_s": int(config.SIM_DURATION_S),
                "time_step_s": int(config.STEP_S),
                "contact_windows": int(len(base_frame)),
                "alpha_grid": {k: list(v) for k, v in GRID.items()},
                "grid_scenarios": int(len(grid_frame)),
                "declared_beam_proxy_trigger_samples_at_nominal_configuration": beam_trigger_samples,
                "maximum_sampled_angular_rate_deg_s": max_sampled_angular_rate,
                "beam_proxy_trigger_threshold_deg_s": float(base_params["OMEGA_TH"]),
                "nominal_mean_eust_s": float(nominal.mean_eust_s),
                "grid_mean_eust_min_s": float(grid_frame.mean_eust_s.min()),
                "grid_mean_eust_max_s": float(grid_frame.mean_eust_s.max()),
                "grid_mean_eust_range_s": float(grid_frame.mean_eust_s.max() - grid_frame.mean_eust_s.min()),
                "average_contact_eust_scenario_width_s": float(envelope.eust_scenario_width_s.mean()),
                "median_contact_eust_scenario_width_s": float(envelope.eust_scenario_width_s.median()),
                "average_contact_eust_scenario_min_s": float(envelope.eust_min_s.mean()),
                "average_contact_eust_scenario_max_s": float(envelope.eust_max_s.mean()),
                "max_additive_vs_component_product_survival_abs_difference": float(
                    grid_frame.max_additive_vs_component_product_survival_abs_diff.max()
                ),
                "uncertainty_interpretation": (
                    "The coefficient combinations have no justified probability weights; report min-max scenario envelopes only, "
                    "not 95% confidence or credible intervals."
                ),
                "alternative_formulation_interpretation": (
                    "Product of independent component survivals is algebraically equivalent to the additive cause-specific hazard model "
                    "when each component survival is exp(-integrated component hazard); this verifies implementation equivalence, "
                    "not an empirically distinct hazard functional form."
                ),
                "limitations": [
                    "Reconstructed start time is inferred from an archived contact row, not the exact accepted-paper run.",
                    "All contacts share one reconstructed geometry scenario and are not independent observations.",
                    "The coefficient grid uses ranges declared in the archived configuration, not validated physical bounds.",
                    "No coefficient probability distributions are justified by available independent physical evidence.",
                    "No empirical physical hazard calibration or alternative non-equivalent physical model validation is claimed.",
                ],
            }
        finally:
            sys.path.remove(str(root))
            for module_name in ("config", "utils", "visibility", "hazard_model", "ranking"):
                sys.modules.pop(module_name, None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    grid_frame.to_csv(args.out_dir / "joint_coefficient_grid.csv", index=False)
    window_frame.to_csv(args.out_dir / "contact_scenario_outputs.csv", index=False)
    envelope.to_csv(args.out_dir / "contact_scenario_envelopes.csv", index=False)
    pd.DataFrame(one_at_a_time_rows).to_csv(args.out_dir / "one_at_a_time.csv", index=False)
    pd.DataFrame(marginal_rows).to_csv(args.out_dir / "marginal_factor_effects.csv", index=False)
    (args.out_dir / "protocol.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "README.md").write_text(
        "# SPACE hazard joint sensitivity audit\n\n"
        "This is a deterministic 3x3x3 scenario grid over the archived Paper 1 coefficient values. "
        "It supplements, but does not replace, the separate one-at-a-time sensitivity. The grid is evaluated on "
        "one reconstructed two-hour contact geometry; contacts are not independent samples. No probability "
        "distribution is assigned to coefficient values, so the reported minima and maxima are scenario envelopes, "
        "not confidence or credible intervals. The product-of-component-survivals check is algebraically equivalent "
        "to the additive hazard model under the same cause-specific hazards; it is not a distinct physical model.\n\n"
        "The exact source archive digest, inferred scenario start, parameter grid, outputs and limitations are recorded "
        "in `protocol.json` and the CSV files. The raw TLE file is not redistributed.\n"
    )
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=True, constrained_layout=True)
        for ax, beam in zip(axes, GRID["ALPHA_BEAM"]):
            panel = grid_frame[grid_frame.alpha_beam == beam].pivot(
                index="alpha_geo", columns="alpha_rain", values="mean_eust_s"
            ).sort_index(ascending=False)
            image = ax.imshow(panel.to_numpy(), cmap="viridis", aspect="auto", vmin=grid_frame.mean_eust_s.min(), vmax=grid_frame.mean_eust_s.max())
            ax.set_title(rf"$\alpha_{{beam}}={beam:g}$")
            ax.set_xticks(range(len(panel.columns)), [f"{x:g}" for x in panel.columns])
            ax.set_yticks(range(len(panel.index)), [f"{x:g}" for x in panel.index])
            ax.set_xlabel(r"$\alpha_{rain}$")
            for i in range(panel.shape[0]):
                for j in range(panel.shape[1]):
                    ax.text(j, i, f"{panel.iloc[i, j]:.0f}", ha="center", va="center", color="white" if panel.iloc[i, j] < (grid_frame.mean_eust_s.mean()) else "black", fontsize=8)
        axes[0].set_ylabel(r"$\alpha_{geo}$")
        colorbar = fig.colorbar(image, ax=axes, shrink=0.86, pad=0.025)
        colorbar.set_label("Mean EUST (s)")
        fig.suptitle("Joint engineering-proxy coefficient sensitivity (447 reconstructed contacts)", fontsize=10)
        fig.savefig(args.out_dir / "joint_sensitivity_heatmap.pdf", bbox_inches="tight")
        fig.savefig(args.out_dir / "joint_sensitivity_heatmap.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        summary["plot_status"] = "not generated: matplotlib is unavailable"
        (args.out_dir / "protocol.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.out_dir)


if __name__ == "__main__":
    main()
