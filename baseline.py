"""Score patches by darkness alone, as a simple baseline for the CNNs: python baseline.py"""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

from idc.data import load_patches, patient_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="Images")
    args = parser.parse_args()

    images, labels, patients = load_patches(args.data)
    darkness = np.array([-image.mean() for image in images])
    aucs = [roc_auc_score(labels[test], darkness[test]) for _, _, test in patient_splits(labels, patients)]
    print("AUC per fold:", " ".join(f"{auc:.3f}" for auc in aucs))
    print(f"Average: {np.mean(aucs):.3f} ± {np.std(aucs, ddof=1):.3f}")


if __name__ == "__main__":
    main()
