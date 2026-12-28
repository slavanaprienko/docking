"""Tests for the training-only site assignment experiment."""

from pathlib import Path
import unittest
import numpy as np

from docking.tributary import chemistry
from research.keystone.rivet import contacts
from research.keystone.rivet.evaluate import recovered


class Assignment(unittest.TestCase):
    def test_global_matching_and_unmatched_sites(self):
        score = np.array([[0.9, 0.8, 0], [0.7, 0.1, 0], [0, 0, 0.0]])
        i, j, a, b = contacts.assign(score)
        self.assertEqual(list(zip(i, j)), [(0, 0), (1, 0)])
        self.assertEqual(list(zip(a, b)), [(0, 1), (1, 0)])
        self.assertAlmostEqual(score[a, b].sum(), 1.5)
        self.assertEqual(len(set(b)), len(b))
        for bad in (np.zeros(3), np.array([[-1.0]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                contacts.assign(bad)

    def test_competition(self):
        xyz = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        left = np.array([0, 1])
        right = np.array([0, 0])
        raw = np.ones(2)
        direct = np.array([0.6, 0.8])
        delta = np.array([0.1, 0.2])
        full = contacts.features(
            xyz, left, right, np.array([1]), np.ones(1), raw, direct, delta
        )
        reuse, unique = np.split(full, 2)
        self.assertEqual(len(contacts.NAMES), 16)
        self.assertAlmostEqual(reuse[1], 1.4)
        self.assertAlmostEqual(unique[1], 0.8)
        self.assertAlmostEqual(unique[5], 0.2)
        self.assertAlmostEqual(unique[9], 0.6)
        self.assertAlmostEqual(unique[13], 0.2)
        self.assertTrue(reuse[10] > unique[10])

    def test_rigid_motion_and_no_cross_pose_influence(self):
        directory = Path(__file__).resolve().parents[1] / "examples/jade"
        system = chemistry.prepare(
            *(
                (directory / name).read_bytes()
                for name in ("receptor.pdb", "query.sdf", "box.json")
            )
        )
        origin = system.box[0]
        xyz = system.ligand[:, :3] + origin
        inp = np.asarray([xyz, xyz + [2.0, 1.0, 1.0], xyz + 1000])
        rows = contacts.measure(system, inp)
        self.assertEqual(rows.shape, (3, 32))
        self.assertGreater(rows[0, 0:4].sum(), 0.0)
        np.testing.assert_array_equal(rows[-1], 0.0)
        np.testing.assert_allclose(rows[:1], contacts.measure(system, inp[:1]))
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        system.protein[:, :3] = system.protein[:, :3] @ rot + [8, 9, 1]
        moved = contacts.measure(system, inp @ rot + [8, 9, 1])
        np.testing.assert_allclose(rows, moved, atol=1e-6)
        with self.assertRaises(ValueError):
            contacts.measure(system, inp[:, :-1, :])

    def test_rescue_accounting(self):
        yes = np.array([True, False, False, True])
        all_choices = np.array([True, True, True, False])
        r = recovered(all_choices, yes & all_choices, yes & all_choices, yes, ~yes)
        self.assertEqual(
            (r["misses"], r["five"], r["nine"], r["recovered_losses"]), (2, 0, 2, 2)
        )
