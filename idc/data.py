"""Load IDC patches and split them by patient."""
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

PATCH_SHAPE = (50, 50, 3)


def load_patches(root, size=64):
    """Return uint8 RGB images, labels and patient ids from ``root/<patient>/<label>/*.png``.

    Patches cut off at the slide edge (not 50x50) are skipped, because resizing
    a sliver to a square distorts it.
    """
    images, labels, patients = [], [], []
    skipped = 0
    for path in sorted(Path(root).glob("*/[01]/*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != PATCH_SHAPE:
            skipped += 1
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(cv2.resize(image, (size, size)))
        labels.append(int(path.parent.name))
        patients.append(path.parent.parent.name)
    if not images:
        raise FileNotFoundError(f"No 50x50 patches found under {root}")
    print(f"Loaded {len(images)} patches from {len(set(patients))} patients, skipped {skipped}")
    return np.stack(images), np.array(labels), np.array(patients)


def svd_compress(images, k, batch_size=512):
    """Rebuild each colour channel from its top ``k`` singular values.

    The 50x50 patches are resized to 64x64, so they have a rank of about 50.
    ``k=50`` therefore returns almost the same image. Use a much smaller ``k``.
    """
    out = np.empty_like(images)
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].astype(np.float32).transpose(0, 3, 1, 2)
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        x = (u[..., :k] * s[..., None, :k]) @ vt[..., :k, :]
        out[start:start + batch_size] = np.clip(np.rint(x), 0, 255).transpose(0, 2, 3, 1)
    return out


def patient_splits(labels, patients, n_splits=5, seed=0):
    """Yield (train, validation, test) indices. No patient is in more than one of them."""
    outer = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for rest, test in outer.split(labels, labels, patients):
        inner = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        train, val = next(inner.split(rest, labels[rest], patients[rest]))
        yield rest[train], rest[val], test
