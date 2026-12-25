"""Predict survival and usable duration from the frozen learned coefficients."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/leo_service_survival"))
from learned_hazard_weights import LearnedServiceHazard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="CSV containing the sixteen named measured input columns")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = LearnedServiceHazard.from_dict(json.loads(args.weights.read_text()))
    frame = pd.read_csv(args.features)
    s = model.predict_survival(frame)
    output = pd.DataFrame({f"survival_{model.bin_seconds*(h+1)/60:g}min": s[:, h] for h in range(model.horizon)})
    output["expected_usable_seconds"] = model.expected_usable_seconds(frame, args.maximum_seconds)
    output[f"drop_probability_{model.bin_seconds*model.horizon/60:g}min"] = 1-s[:, -1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Predicted {len(output)} rows from frozen coefficients: {args.output}")


if __name__ == "__main__":
    main()
