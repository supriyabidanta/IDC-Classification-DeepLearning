import numpy as np
import torch

from idc.models import CNN, TwoInputCNN
from train import augment, best_threshold


def test_inputs_of_one_patch_stay_aligned():
    images = np.random.default_rng(0).integers(0, 256, (8, 64, 64, 3), dtype=np.uint8)
    first, second = augment([images, images], np.random.default_rng(1))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, images)
    # Flips and rotations move pixels but do not change them.
    np.testing.assert_array_equal(np.sort(first.reshape(8, -1)), np.sort(images.reshape(8, -1)))


def test_threshold_separates_the_classes():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    np.testing.assert_array_equal(p >= best_threshold(y, p), y == 1)


def test_models_return_one_logit_per_patch():
    x = torch.zeros(4, 3, 64, 64)
    assert CNN()(x).shape == (4,)
    assert TwoInputCNN()(x, x).shape == (4,)
