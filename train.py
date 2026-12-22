"""Compare CNNs for IDC patch classification with patient-level cross-validation.

Example: python train.py --images Images --out results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.nn.functional import binary_cross_entropy_with_logits

from idc.data import load_patches, patient_splits, svd_compress
from idc.models import CNN, TwoInputCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Each experiment is a model and the image versions that it reads.
# "two_input_same" is the control: if the SVD branch adds information,
# "two_input_svd" must beat a network of the same size that sees the original twice.
EXPERIMENTS = {
    "cnn_original": (CNN, ("original",)),
    "cnn_svd": (CNN, ("svd",)),
    "two_input_svd": (TwoInputCNN, ("original", "svd")),
    "two_input_same": (TwoInputCNN, ("original", "original")),
}


def augment(batch, rng):
    """Flip and rotate. All inputs of one patch get the same transform."""
    turns = int(rng.integers(4))
    flip = rng.integers(2, size=len(batch[0])).astype(bool)
    out = []
    for x in batch:
        x = x.copy()
        x[flip] = x[flip, :, ::-1]
        out.append(np.rot90(x, turns, axes=(1, 2)))
    return out


def forward(model, batch):
    """Run the model on uint8 images of shape (n, height, width, 3) and return logits."""
    inputs = [torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
              .to(DEVICE, torch.float32, memory_format=torch.channels_last) / 255 for x in batch]
    with torch.autocast(DEVICE, torch.bfloat16):
        logits = model(*inputs)
    return logits.float()


def predict(model, views, idx, batch_size=512):
    model.eval()
    with torch.no_grad():
        logits = [forward(model, [view[idx[i:i + batch_size]] for view in views])
                  for i in range(0, len(idx), batch_size)]
    return torch.cat(logits).sigmoid().cpu().numpy()


def best_threshold(y, p):
    """Threshold with the highest balanced accuracy. Only call this on validation data."""
    fpr, tpr, thresholds = roc_curve(y, p)
    return float(min(thresholds[np.argmax(tpr - fpr)], 1.0))


def fit(build, views, y, train, val, args, seed):
    """Train on ``train`` and keep the weights of the epoch with the best validation AUC."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build().to(DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # IDC+ patches are the minority, so they count for more in the loss.
    positive_weight = torch.tensor((1 - y[train].mean()) / y[train].mean(), dtype=torch.float32, device=DEVICE)
    best_auc, best_state, waited = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order) - args.batch_size + 1, args.batch_size):
            idx = order[start:start + args.batch_size]
            logits = forward(model, augment([view[idx] for view in views], rng))
            target = torch.from_numpy(y[idx].astype(np.float32)).to(DEVICE)
            loss = binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        auc = roc_auc_score(y[val], predict(model, views, val))
        print(f"    epoch {epoch + 1}: validation AUC {auc:.3f}", flush=True)
        if auc > best_auc:
            best_auc, waited = auc, 0
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        else:
            waited += 1
            if waited >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def evaluate(y, p, threshold):
    pred = p >= threshold
    return {
        "auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "accuracy": float((pred == y).mean()),
        "majority_accuracy": float(max(y.mean(), 1 - y.mean())),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="Images")
    parser.add_argument("--out", default="results")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--svd-k", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images, y, patients = load_patches(args.images)
    views = {"original": images}
    if any("svd" in EXPERIMENTS[name][1] for name in args.experiments):
        views["svd"] = svd_compress(images, args.svd_k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for fold, (train, val, test) in enumerate(patient_splits(y, patients, seed=args.seed)):
        if fold not in args.folds:
            continue
        for name in args.experiments:
            print(f"fold {fold}, {name}", flush=True)
            build, inputs = EXPERIMENTS[name]
            x = [views[key] for key in inputs]
            model = fit(build, x, y, train, val, args, args.seed + fold)
            threshold = best_threshold(y[val], predict(model, x, val))
            metrics = evaluate(y[test], predict(model, x, test), threshold)
            record = {"experiment": name, "fold": fold, "threshold": threshold,
                      "test_patients": sorted(set(patients[test].tolist())),
                      "test_patches": len(test), "settings": vars(args), **metrics}
            (out / f"{name}_fold{fold}.json").write_text(json.dumps(record, indent=2))
            print(f"    test AUC {metrics['auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
