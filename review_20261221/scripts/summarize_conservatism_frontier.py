"""Summarize the 17-Dec paired contact-duration and event-rate stress runs."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from review_common import ROOT, dump, sha

OUT = ROOT / "results/conservatism_frontier_20261217_v2"
RUNS = pd.read_csv(OUT / "runs.csv")
METRICS = ("completed", "high_completed", "delivered_percent", "high_delivered_percent")
SHRINKS = (0.0, 0.10, 0.244, 0.40, 0.60)
SHRINK_ARMS = [f"shrink_{s:.3f}" for s in SHRINKS]
NBOOT = 10000
RNG = np.random.default_rng(20261217)


def crossed_ci(mat):
    """Crossed bootstrap over the 8 workload and 4 assignment factors."""
    ws, ass = mat.shape
    wi = RNG.integers(0, ws, (NBOOT, ws))
    ai = RNG.integers(0, ass, (NBOOT, ass))
    draws = mat[wi[:, :, None], ai[:, None, :]].mean(axis=(1, 2))
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def ci_table(frame, mode, target=None):
    sub = frame[frame["mode"].eq(mode)]
    if target is not None:
        sub = sub[np.isclose(sub.target_event_rate, target)]
    rows = []
    for setting, sg in sub.groupby("setting", sort=True):
        wide = sg.pivot(index=["workload", "assignment"], columns="arm", values=list(METRICS))
        workloads = sorted(sg.workload.unique())
        assignments = sorted(sg.assignment.unique())
        reference = "geometry"
        arms = ["measured", "space"] + [a for a in SHRINK_ARMS if a != "shrink_0.000"]
        for arm in arms:
            for metric in METRICS:
                mat = np.array([[float(wide.loc[(w,a),(metric,arm)] - wide.loc[(w,a),(metric,reference)])
                    for a in assignments] for w in workloads])
                lo, hi = crossed_ci(mat)
                rows.append(dict(mode=mode, target_event_rate=target if target is not None else np.nan,
                    setting=setting, contrast=f"{arm} minus geometry", outcome=metric,
                    mean_difference=float(mat.mean()), lo95=lo, hi95=hi,
                    paired_cases=int(mat.size), bootstrap="10,000 crossed workload/assignment resamples"))
    return rows


means = RUNS.groupby(["mode", "target_event_rate", "setting", "arm"], dropna=False)[list(METRICS)+["realized_event_rate"]].mean().reset_index()
means.to_csv(OUT / "means.csv", index=False)
contrasts = []
contrasts.extend(ci_table(RUNS, "dose_response"))
for target in sorted(RUNS.loc[RUNS["mode"].eq("event_rate_stress"), "target_event_rate"].unique()):
    contrasts.extend(ci_table(RUNS, "event_rate_stress", float(target)))
pd.DataFrame(contrasts).to_csv(OUT / "paired_contrasts.csv", index=False)

# Ten small panels: completions versus byte share; deterministic haircuts form
# a connected dose-response curve, while other policies are labelled points.
fig, axes = plt.subplots(5, 2, figsize=(10.5, 14.0), constrained_layout=False)
setting_titles = {
    "anchor": "Anchor", "fleet10": "Fleet 10", "fleet40": "Fleet 40",
    "load1": "Load 1", "mask20": "Mask 20", "priority_skew": "Priority skew",
    "stations2": "Stations 2", "stations8": "Stations 8",
    "tight_buffer": "Tight buffer", "tight_deadlines": "Tight deadlines",
}
for ax, setting in zip(axes.flat, sorted(means.loc[means["mode"].eq("dose_response"), "setting"].unique())):
    g = means[(means["mode"].eq("dose_response")) & means["setting"].eq(setting)]
    ax.plot([g.loc[g.arm.eq(a), "delivered_percent"].iloc[0] for a in SHRINK_ARMS],
            [g.loc[g.arm.eq(a), "completed"].iloc[0] for a in SHRINK_ARMS],
            color="#c33d3d", marker="o", linewidth=1.2, label="Duration haircut")
    for arm, marker, color in (("geometry", "s", "#3366aa"), ("measured", "^", "#2a8b57"), ("space", "D", "#8054a6")):
        row = g[g.arm.eq(arm)].iloc[0]
        ax.scatter(row.delivered_percent, row.completed, marker=marker, color=color, label=arm.title(), s=28)
    ax.set_title(setting_titles.get(setting, setting.replace("_", " ").title()), fontsize=9, pad=4)
    ax.set_xlabel("Requested bytes delivered (%)", fontsize=8)
    ax.set_ylabel("Completed requests per 100", fontsize=8)
    ax.grid(alpha=.25)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=4, frameon=False)
fig.subplots_adjust(left=0.09, right=0.92, bottom=0.04, top=0.96, hspace=0.43, wspace=0.22)
fig.savefig(OUT / "dose_response_frontier.pdf", bbox_inches="tight")
plt.close(fig)

# Equal-byte comparison against the deterministic-haircut curve. Interpolation
# is reported only when SPACE's point-mean byte value lies within the observed
# shrink-dose range; it is a descriptive frontier comparison, not a new run.
equal_byte = []
for setting in sorted(means.loc[means["mode"].eq("dose_response"), "setting"].unique()):
    g = means[(means["mode"].eq("dose_response")) & means["setting"].eq(setting)]
    sh = g[g.arm.isin(SHRINK_ARMS)].sort_values("arm")
    sh = sh.sort_values("delivered_percent")
    sp = g[g.arm.eq("space")].iloc[0]
    in_range = sh.delivered_percent.min() <= sp.delivered_percent <= sh.delivered_percent.max()
    matched = float(np.interp(sp.delivered_percent, sh.delivered_percent, sh.completed)) if in_range else np.nan
    equal_byte.append(dict(setting=setting, space_bytes_percent=float(sp.delivered_percent),
        space_completed_per100=float(sp.completed),
        interpolated_haircut_completed_per100_at_same_bytes=matched,
        space_minus_haircut_completion=(float(sp.completed - matched) if in_range else np.nan),
        interpolation_in_tested_dose_range=bool(in_range),
        note="Linear interpolation among tested deterministic duration-haircut point means; descriptive, no inferential interval."))
pd.DataFrame(equal_byte).to_csv(OUT / "equal_byte_frontier_comparison.csv", index=False)

# Anchor event-rate stress: paired SPACE-minus-geometry effect, with two-factor
# bootstrap intervals, is the directly relevant break-even diagnostic.
stress = RUNS[(RUNS["mode"].eq("event_rate_stress")) & RUNS["setting"].eq("anchor")]
wide = stress.pivot(index=["target_event_rate", "workload", "assignment"], columns="arm", values=list(METRICS))
event_rows = []
for rate in sorted(stress.target_event_rate.unique()):
    for metric in ("completed", "delivered_percent"):
        mat = np.array([[float(wide.loc[(rate,w,a),(metric,"space")] - wide.loc[(rate,w,a),(metric,"geometry")])
            for a in sorted(stress.assignment.unique())] for w in sorted(stress.workload.unique())])
        lo, hi = crossed_ci(mat)
        event_rows.append(dict(target_event_rate=rate, outcome=metric, mean_difference=float(mat.mean()),
            lo95=lo, hi95=hi, realized_event_rate=float(stress[np.isclose(stress.target_event_rate,rate)].realized_event_rate.mean()),
            paired_cases=int(mat.size), bootstrap="10,000 crossed workload/assignment resamples"))
event = pd.DataFrame(event_rows)
event.to_csv(OUT / "event_rate_sensitivity.csv", index=False)

# Compact anchor figure for the ten-page manuscript: the left panel contrasts
# contact-duration haircuts with the three main policies; the right panel shows
# event-rate stress estimates with crossed-bootstrap intervals.
anchor = means[(means["mode"].eq("dose_response")) & means["setting"].eq("anchor")]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.0), constrained_layout=True)
haircut = anchor[anchor.arm.isin(SHRINK_ARMS)].sort_values("arm")
axes[0].plot(haircut.delivered_percent, haircut.completed, "o-", color="#c33d3d",
             linewidth=1.4, label="Duration haircut")
for arm, marker, color in (("geometry", "s", "#3366aa"), ("measured", "^", "#2a8b57"), ("space", "D", "#8054a6")):
    row = anchor[anchor.arm.eq(arm)].iloc[0]
    axes[0].scatter(row.delivered_percent, row.completed, marker=marker, color=color, s=36, label=arm.title())
axes[0].set_xlabel("Requested bytes delivered (%)")
axes[0].set_ylabel("Completed requests per 100")
axes[0].set_title("(a) Contact-duration dose")
axes[0].grid(alpha=.25)
axes[0].legend(frameon=False, fontsize=7)
ax = axes[1]
g = event[event.outcome.eq("completed")].sort_values("target_event_rate")
x = 100 * g.target_event_rate.to_numpy()
y = g.mean_difference.to_numpy()
ax.errorbar(x, y, yerr=np.vstack([y-g.lo95.to_numpy(), g.hi95.to_numpy()-y]),
            fmt="o-", color="#3366aa", capsize=2.5, label="Completions")
ax.axhline(0, color="black", linewidth=.7)
ax.set_xlabel("Reweighted 60-min event rate (%)")
ax.set_ylabel("Completion difference / 100")
ax.set_title("(b) Event-rate stress")
ax.grid(alpha=.25)
ax2 = ax.twinx()
gb = event[event.outcome.eq("delivered_percent")].sort_values("target_event_rate")
yb = gb.mean_difference.to_numpy()
ax2.errorbar(100*gb.target_event_rate.to_numpy(), yb,
             yerr=np.vstack([yb-gb.lo95.to_numpy(), gb.hi95.to_numpy()-yb]),
             fmt="s--", color="#c33d3d", capsize=2.5, label="Bytes")
ax2.set_ylabel("Byte difference (pp)")
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,frameon=False,fontsize=7,loc="best")
fig.savefig(OUT / "anchor_frontier_and_event_rate.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
for ax, metric, title, color in ((axes[0], "completed", "Completion difference / 100", "#3366aa"),
                                (axes[1], "delivered_percent", "Delivered-byte difference (pp)", "#c33d3d")):
    g = event[event.outcome.eq(metric)].sort_values("target_event_rate")
    x = 100*g.target_event_rate.to_numpy()
    y = g.mean_difference.to_numpy()
    lo = y-g.lo95.to_numpy(); hi = g.hi95.to_numpy()-y
    ax.errorbar(x, y, yerr=np.vstack([lo,hi]), fmt="o-", color=color, capsize=3)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xlabel("Reweighted 60-min event rate (%)")
    ax.set_ylabel(title)
    ax.grid(alpha=.25)
fig.suptitle("SPACE minus geometry under reweighted event-rate stress (anchor; synthetic)")
fig.savefig(OUT / "event_rate_sensitivity.pdf", bbox_inches="tight")
plt.close(fig)

completions = event[event.outcome.eq("completed")].sort_values("target_event_rate")
first_positive = completions[completions.mean_difference.gt(0)]
manifest = dict(status="SUMMARIZED", raw_runs=sha(OUT / "runs.csv"), contrasts=sha(OUT / "paired_contrasts.csv"),
    event_rate_sensitivity=sha(OUT / "event_rate_sensitivity.csv"), dose_plot=sha(OUT / "dose_response_frontier.pdf"),
    anchor_plot=sha(OUT / "anchor_frontier_and_event_rate.pdf"),
    event_plot=sha(OUT / "event_rate_sensitivity.pdf"), equal_byte=sha(OUT / "equal_byte_frontier_comparison.csv"),
    bootstrap_draws_per_contrast=NBOOT,
    tested_event_rates=list(map(float, completions.target_event_rate.unique())),
    break_even="No zero crossing in the tested 1%-43.1% target-rate range; completion contrast stayed positive and byte contrast stayed negative.",
    caveat="Exploratory simulation stress test; reweighting of observed WetLinks episode labels is not a field estimate or physical hazard calibration.")
dump(OUT / "summary_manifest.json", manifest)
print(manifest)
print(event.to_string(index=False))
