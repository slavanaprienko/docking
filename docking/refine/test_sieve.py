"""Regression checks for Sieve's cheap full-archive selection."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import sieve


class SieveTests(unittest.TestCase):
    def test_relative_scores_and_ties(self):
        scores = np.array([2., 2., 3., 500.])
        np.testing.assert_equal(sieve.percentiles(scores), [.25, .25, .625, .875])
        result = sieve.relative(scores)
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(abs(result).max(), 8)
        self.assertEqual(result[0], result[1])

    def test_preserves_ordinary_and_adds_fixed_budget(self):
        poses = np.zeros((8, 2, 3))
        poses[:, :, 0] = np.array([0, .1, .2, 1, 2, 3, 4, 5])[:, None]
        scores = np.arange(8, dtype=float)[::-1]
        ordinary = np.array([0, 3])
        retained, added = sieve.select(poses, scores, ordinary, additional=3, diversity=.75)
        np.testing.assert_equal(added, [4, 5, 6])
        self.assertTrue(np.isin(ordinary, retained).all())
        self.assertEqual(len(retained), 5)
        distances = cdist(poses.reshape(8, -1), poses.reshape(8, -1)) / np.sqrt(2)
        actual = sieve.select(poses, scores, ordinary, additional=3, diversity=.75, distances=distances)
        np.testing.assert_equal(actual, (retained, added))
        _, added = sieve.select(poses, scores, ordinary, additional=3, diversity=30.)
        np.testing.assert_equal(added, [1, 2, 4])

    def test_equal_width_site_and_box_features(self):
        rng = np.random.default_rng(17)
        poses = rng.normal(size=(15, 4, 3))
        receptor_xyz = rng.normal(size=(22, 3)) * 3
        receptor = SimpleNamespace(xyz=receptor_xyz, tree=cKDTree(receptor_xyz), radius=np.full(22, 1.7),
                                   acceptor=np.arange(22) % 2 == 0, donor=np.arange(22) % 3 == 0,
                                   hydrophobic=np.arange(22) % 3 == 1, charge=np.linspace(-1, 1, 22),
                                   metal=np.arange(22) == 2, residue_index=np.arange(22) // 4,
                                   h_donor=np.zeros(22), h_acceptor=np.zeros(22), burial=np.ones(22))
        description = np.zeros((4, 3))
        description[:, 2] = 1.7
        ligand = SimpleNamespace(atom_names=("a", "b", "c", "d"), description=description,
                                 donor=np.array([True, False, False, False]), acceptor=np.array([False, True, False, False]),
                                 hydrophobic=np.array([False, False, True, True]))
        energy, elements = np.arange(15, dtype=float), np.array([7, 8, 6, 6])
        args = (poses, elements, energy, -energy, -energy, receptor, ligand, ligand.atom_names)
        box = sieve.features(*args)
        site = sieve.features(*args, marker=poses[0], marker_elements=elements)
        self.assertEqual(box.shape, site.shape)
        self.assertEqual(box.shape[0], len(poses))
        self.assertTrue(np.isfinite(box).all() and np.isfinite(site).all())
        self.assertTrue(np.all(box[:, -1] == 0) and np.all(site[:, -1] == 1))


if __name__ == "__main__":
    unittest.main()
