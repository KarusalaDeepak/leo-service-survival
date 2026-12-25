"""Reconstruct in a new directory and verify against published records."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

release = Path(__file__).resolve().parents[1]
repo = release.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("scratch", type=Path, help="new directory outside checkout, or existing replay directory with --check-e2")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--check-e2", action="store_true", help="only check an existing replay's E2 results")
parser.add_argument("--oneweb", type=Path, help="extracted 202501 directory")
args = parser.parse_args()
root = args.scratch.resolve()
if not args.check_e2 and (root == repo or repo in root.parents or root.exists()):
    parser.error("use a new directory outside the checkout")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"


def run(*cmd):
    subprocess.run([sys.executable, *cmd], cwd=root, check=True)


def compare(actual, expected, keys=(), omit=()):
    def load(path):
        frame = pd.read_csv(path).drop(columns=list(omit))
        if keys:
            frame = frame.set_index(list(keys), verify_integrity=True).sort_index()
        return frame
    pd.testing.assert_frame_equal(load(actual), load(expected), check_dtype=False,
                                  atol=1e-10, rtol=1e-10)
    print("Verified", expected.relative_to(release), flush=True)


def verify_e2(directory):
    saved = release / "results"
    runs = pd.read_csv(directory / "runs.csv")
    expected = pd.read_csv(saved / "e2/runs.csv").drop(columns="runtime_seconds")
    keys = ["case", "arm"]
    def indexed(frame):
        return frame.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(indexed(runs[expected.columns]), indexed(expected),
                                  atol=1e-10, rtol=1e-10)
    diagnostics = ["setup_overhead_s", "chunk_actions", "mean_chunk_s", "modeled_setup_seconds"]
    setup = pd.read_csv(saved / "setup_sensitivity/case_results.csv")
    anchor = runs.loc[runs.scenario.eq("anchor"), keys + diagnostics]
    target = setup.loc[setup.setup_overhead_s.eq(10), keys + diagnostics]
    pd.testing.assert_frame_equal(indexed(anchor), indexed(target), atol=1e-10, rtol=1e-10)
    for name in ("anchor_simultaneous_intervals", "anchor_action_trace_changes"):
        compare(directory / (name + ".csv"), saved / "e2" / (name + ".csv"))
    print("Verified", len(runs), "primary runs and", len(anchor), "anchor setup records")


if args.check_e2:
    verify_e2(root / "results/space_measured_bridge_20261216_v2/controller")
    sys.exit(0)
os.environ.setdefault("MPLCONFIGDIR", str(root / ".mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(root / ".cache"))
shutil.copytree(repo / "review_20261213", root)
for folder in ("scripts", "src", "support", "inputs"):
    shutil.copytree(release / folder, root / folder, dirs_exist_ok=True)
frozen = root / "support/frozen_r61/results"
pred = repo / "results/reviewer_prediction_release/wetlinks_all_pipeline_horizon_predictions.csv.gz"
dest = frozen / "reviewer_prediction_release"
dest.mkdir(parents=True, exist_ok=True)
shutil.copy2(pred, dest)
validated = frozen / "r59_calibration/validated"
validated.mkdir(parents=True, exist_ok=True)
shutil.copy2(root / "inputs/verified_episode_calendar.csv", validated)
run("scripts/rebuild_review_predictions.py", "--public-predictions", pred,
    "--output", validated / "evaluation_predictions.csv.gz")
run("scripts/run_oneweb_transfer.py", "--help")
run("-m", "pytest", "-q", "-rs", "tests")
bridge = root / "results/space_measured_bridge_20261216_v2"
saved = release / "results"
run("scripts/run_space_measured_bridge.py")
run("scripts/recompute_e1_assumed_native_resolution.py")
run("scripts/recompute_e1_rank_correlations_native15.py")
for name in ("e1_summary", "e1_native15_summary", "e1_rank_correlations_native15",
             "e5_space_scenario_ranges", "e5_uncertainty_limits"):
    compare(bridge / (name + ".csv"), saved / "e1" / (name + ".csv"))
if args.oneweb:
    jan = args.oneweb.resolve()
    run("scripts/run_oneweb_transfer.py", "--ping-file",
        jan / "ping/202501/ping-oneweb-gw-250107-075911.txt",
        "--aim-dir", jan / "aim/202501", "--outdir", root / "oneweb")
    compare(root / "oneweb/metrics.csv", saved / "oneweb/metrics.csv")
run("scripts/run_space_measured_contact_controllers.py", "--workers", str(args.workers))
verify_e2(bridge / "controller")
