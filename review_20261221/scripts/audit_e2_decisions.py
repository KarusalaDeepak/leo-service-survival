"""Audit the archived synthetic E2 case pairs; no external data required."""
import argparse
from pathlib import Path

import pandas as pd


def compare(path):
    runs = pd.read_csv(path)
    keys = ["case", "scenario", "workload", "assignment"]
    values = ["action_sha256", "completed", "high_completed"]
    wide = runs.pivot(index=keys, columns="arm", values=values)
    if (len(wide) != 320 or wide.isna().any().any()
            or set(runs.arm) != {"geometry_only", "space_assumed", "measured_frozen"}):
        raise ValueError("Incomplete E2 matched design")
    changes = pd.DataFrame(index=wide.index)
    for field in values:
        measured = wide[field]["measured_frozen"]
        geometry = wide[field]["geometry_only"]
        if field == "action_sha256":
            changes["actions_changed"] = measured != geometry
        else:
            changes[field + "_delta"] = measured.astype(int) - geometry.astype(int)
    return changes.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Create a new case-level CSV")
    args = parser.parse_args()
    results = Path(__file__).resolve().parents[1] / "results"
    folder = results / "e2"
    if not (folder / "runs.csv").exists():
        folder = results / "space_measured_bridge_20261216_v2" / "controller"
    result = compare(folder / "runs.csv")
    if args.export:
        result.to_csv(args.export, mode="x", index=False)
    else:
        pd.testing.assert_frame_equal(result, pd.read_csv(folder / "decision_changes.csv"))
    changed = result[result.completed_delta != 0]
    print(len(result), "cases;", result.actions_changed.sum(), "action differences;",
          len(changed), "completion differences;",
          result.high_completed_delta.ne(0).sum(), "high-priority count differences")
    print(changed.to_string(index=False))
