"""Print a Markdown table of the cross-validation results: python summarize.py results"""
import json
import sys
from pathlib import Path

import pandas as pd

METRICS = ["auc", "average_precision", "balanced_accuracy", "accuracy", "precision", "recall"]


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    rows = pd.DataFrame(json.loads(p.read_text()) for p in sorted(folder.glob("*_fold*.json")))
    print("| Model | Folds | " + " | ".join(METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for name, group in rows.groupby("experiment", sort=False):
        cells = [f"{group[m].mean():.3f} ± {group[m].std():.3f}" for m in METRICS]
        print(f"| {name} | {len(group)} | " + " | ".join(cells) + " |")
    auc = rows.pivot(index="fold", columns="experiment", values="auc")
    print("\nTest AUC per fold\n\n" + auc.round(3).to_string())


if __name__ == "__main__":
    main()
