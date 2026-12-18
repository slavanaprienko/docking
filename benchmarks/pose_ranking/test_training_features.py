from hashlib import sha256
import unittest

import numpy as np

from benchmarks.pose_ranking.train import input_fingerprints
from benchmarks.pose_ranking.training_features import from_archive, from_contacts, training_arrays


def fixture():
    i, j, k = np.indices((25, 3, 3))
    xyz = ((i * 3 + j * 5 + k * 7) % 31).astype(np.float32) / 4
    energy = ((np.arange(25) * 17) % 23 // 3).astype(np.float32) / 2 - 5
    contacts = ((np.arange(25 * 81).reshape(25, 81) * 11) % 193).astype(np.float32) / 16
    native = np.ones((25, 195), dtype=np.float32)
    native[:, 4:85] = contacts
    return {"poses_A": xyz, "native_energy": energy, "features": native,
            "baseline_indices": np.array([2, 0, 1], dtype=np.uint32)}


class TrainingFeaturesTests(unittest.TestCase):
    def test_historical_matrix_fixture(self):
        archive = fixture()
        replay = from_archive(archive)
        self.assertEqual(replay.shape, (25, 195))
        self.assertEqual(replay.dtype, np.dtype("float32"))
        # Captured from the historical consensus + feat functions with
        # NumPy 1.26.4. The fixture exercises ties at the quintile boundary.
        if np.__version__ == "1.26.4":
            self.assertEqual(sha256(replay).hexdigest(),
                             "5b99d13c865da6441ba11983e97fe02928f01d2fa718a8cc4b41b6575e429755")
        np.testing.assert_array_equal(replay[:, 4:85], archive["features"][:, 4:85])
        archive["features"][:, :4] = 23
        archive["features"][:, 85:] = -123
        np.testing.assert_array_equal(from_archive(archive), replay)

    def test_training_labeled_arrays_keep_original_dtype_and_order(self):
        archive = fixture()
        labels = np.linspace(.1, 10, 25, dtype=np.float64)
        table = training_arrays(archive, labels)
        self.assertEqual(list(table), ["native_energy", "features", "baseline_indices", "rmsd_A"])
        self.assertEqual(table["baseline_indices"].dtype, np.dtype("int64"))
        np.testing.assert_array_equal(table["baseline_indices"], archive["baseline_indices"])
        self.assertEqual(table["rmsd_A"].dtype, np.dtype("float64"))
        np.testing.assert_array_equal(table["rmsd_A"].view("u8"), labels.view("u8"))

    def test_one_pose_preserves_legacy_nearest_distance_caps(self):
        x = from_contacts(np.zeros((1, 1, 3)), [-2], np.zeros((1, 81)))
        self.assertEqual(x.shape, (1, 195))
        np.testing.assert_array_equal(x[0, [166, 167, 184, 185]], [16., 0., 16., 0.])

    def test_rejects_nonfinite_labels_and_bad_baseline_indices(self):
        archive = fixture()
        with self.assertRaisesRegex(ValueError, "baseline indices or RMSDs"):
            training_arrays(archive, [np.nan] * 25)
        archive["baseline_indices"] = np.array([25])
        with self.assertRaisesRegex(ValueError, "baseline indices or RMSDs"):
            training_arrays(archive, np.ones(25))

    def test_sampled_array_fingerprints_include_dtypes_and_group_lengths(self):
        x = np.arange(8, dtype=np.float32).reshape(2, 4)
        labels = np.array([1., 2.], dtype=np.float64)
        values = input_fingerprints((x, labels, np.ones(2), [1, 1]))
        self.assertEqual(values["features"], {"shape": [2, 4], "dtype": x.dtype.str,
                                              "sha256": sha256(x).hexdigest()})
        self.assertEqual(values["rmsd_A"]["sha256"], sha256(labels).hexdigest())
        self.assertEqual(values["group_lengths"]["dtype"], np.dtype("int64").str)


if __name__ == "__main__":
    unittest.main()
