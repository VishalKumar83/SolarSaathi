"""Train the solar yield model on the Kaggle Indian plant data.

    python train.py                  # reads data/kaggle/*.csv
    python train.py --data path/to/folder

Writes models/yield_model.joblib and models/metrics.json. The app picks the model up
automatically on its next start.
"""

import argparse
import json
from pathlib import Path

from solarsaathi.model import ROOT, load_kaggle, save_model, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "kaggle")
    ap.add_argument("--holdout-days", type=int, default=7)
    ap.add_argument("--plants", type=int, nargs="+", default=[1],
                    help="Plants to train on (default 1; plant 2 has faulty inverters)")
    args = ap.parse_args()

    df = load_kaggle(args.data)
    print(f"Loaded {len(df):,} rows from {df['time'].min()} to {df['time'].max()}")
    model = train(df, holdout_days=args.holdout_days, plants=tuple(args.plants))
    save_model(model)
    print(json.dumps(model.metrics, indent=2))
    m = model.metrics
    print(f"\nHeld-out last {args.holdout_days} days: R2 {m['r2']:.3f} (physics baseline {m['physics_r2']:.3f}), "
          f"MAE {m['mae']:.3f} (baseline {m['physics_mae']:.3f}) as a fraction of rated output.")
    f = m["module_temp_formula"]
    print(f"Panel temp = {f['t_air']:.2f} x air temp + {f['g']:.1f} x sunlight {f['intercept']:+.1f}  "
          f"(test R2 {m['module_temp_r2']:.3f})")
    print(f"Heat penalty: {m['heat_penalty_pct_per_degC']:.2f}% output per deg C of panel temperature")


if __name__ == "__main__":
    main()
