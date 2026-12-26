import numpy as np

from idc.data import patient_splits, svd_compress


def test_no_patient_is_shared_between_splits():
    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(30).astype(str), 40)
    labels = rng.integers(0, 2, len(patients))
    tested = []
    for train, val, test in patient_splits(labels, patients):
        groups = [set(patients[i]) for i in (train, val, test)]
        assert not groups[0] & groups[1]
        assert not groups[0] & groups[2]
        assert not groups[1] & groups[2]
        assert sum(len(i) for i in (train, val, test)) == len(patients)
        tested.extend(test)
    assert sorted(tested) == list(range(len(patients)))


def test_svd_keeps_everything_at_full_rank_and_loses_detail_at_low_rank():
    images = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    np.testing.assert_array_equal(svd_compress(images, 64), images)
    assert np.abs(svd_compress(images, 5).astype(int) - images).mean() > 10
