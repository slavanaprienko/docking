import unittest

import numpy as np

from kinase_transfer import (
    endpoint_labels, fit_fold, paired_bootstrap_ap, shuffle_receptors, summarize_scores,
    validate_davis_overlap, validate_split,
)


class KinaseTransferTests(unittest.TestCase):
    def test_split_rejects_each_grouping_overlap(self):
        folds = [0, 0, 1]
        parents, scaffolds, groups = ["a", "b", "c"], ["x", "x", "y"], [1, 1, 2]
        validate_split(folds, parents, scaffolds, groups)
        with self.assertRaisesRegex(ValueError, "parent"):
            validate_split(folds, ["a", "b", "a"], scaffolds, groups)
        with self.assertRaisesRegex(ValueError, "scaffold"):
            validate_split(folds, parents, ["x", "x", "x"], groups)
        with self.assertRaisesRegex(ValueError, "group"):
            validate_split(folds, parents, scaffolds, [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "held scaffold"):
            validate_davis_overlap(parents, scaffolds, ["other"], ["y"])

    def test_thresholds_are_strict_at_80_and_20(self):
        labels = endpoint_labels(np.array([[80, 0], [81, 20], [81, 19.9], [np.nan, np.nan]]))
        np.testing.assert_equal(labels["active"], [[0, 0], [1, 0], [1, 0], [np.nan, np.nan]])
        np.testing.assert_equal(labels["strict_selective"], [[0, 0], [0, 0], [1, 0], [np.nan, np.nan]])
        with self.assertRaisesRegex(ValueError, "every target"):
            endpoint_labels([[np.nan, 1], [70, 50]])

    def test_target_shuffle_preserves_compound_and_state(self):
        scores = np.arange(48).reshape(8, 3, 2)
        shuffled = shuffle_receptors(scores, np.random.default_rng(2))
        self.assertFalse(np.array_equal(scores, shuffled))
        for original, permuted in zip(scores, shuffled):
            self.assertEqual({tuple(block) for block in original}, {tuple(block) for block in permuted})

    def test_fold_refuses_held_labels_and_falls_back_without_docking(self):
        ligand = np.array([[.3, .8], [.5, .3], [.2, .7], [.1, .5]])
        native = -np.arange(16, dtype=float).reshape(4, 2, 2)
        native[-1] = np.nan
        held = np.array([False, False, False, True])
        assays = [[0, 90], [90, 0], [0, 90], [np.nan, 1]]
        args = ligand, [10, 12, 13, 11], native
        with self.assertRaisesRegex(ValueError, "Held labels"):
            fit_fold(*args, assays, held)
        assays[-1][-1] = np.nan
        preds = fit_fold(*args, assays, held)
        for arms in preds.values():
            np.testing.assert_equal(arms["hybrid"], arms["calibrated_ligand"])
            np.testing.assert_equal(arms["frozen_ligand"], ligand[held])

    def test_equal_budget_and_group_bootstrap(self):
        scores = np.array([[4, 3], [3, 4], [2, 1], [1, 2]])
        labels = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=bool)
        result = summarize_scores(scores, labels, np.array([0, 0, 1, 1]), ["x", "y"],
                                  np.array(["a", "b", "c", "d"]), budget=1)
        self.assertEqual((result["hits"], result["nominations"]), (4, 4))
        boot = paired_bootstrap_ap(scores, scores, labels, ["f0", "f0", "f1", "f1"], draws=10)
        self.assertEqual(boot, {"draws": 10, "interval95": [0, 0]})


if __name__ == "__main__":
    unittest.main()
