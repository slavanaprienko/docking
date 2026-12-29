"""Tests for the training-only site assignment experiment."""

from pathlib import Path
import unittest
import numpy as np

from docking.tributary import chemistry
from research.keystone.rivet import contacts, water
from research.keystone.rivet.evaluate import recovered


class Assignment(unittest.TestCase):
    def test_distinct_water_positions(self):
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 5.0]])
        take = water.separate(points, np.array([0.8, 0.7, 0.6]))
        np.testing.assert_array_equal(take, [0, 2])
        self.assertEqual(len(water.separate(np.zeros((0, 3)), np.zeros(0))), 0)

    def test_link_competition(self):
        d = np.array([[0.50, 0.41], [0.01, 0.03]])
        b = np.array([[0.40, 0.50], [0.36, 0.0]])
        straight, bridged = water.compete(d, b)
        self.assertAlmostEqual(straight.sum() + bridged.sum(), 0.86)
        self.assertFalse((straight * bridged).any())
        self.assertTrue(np.all(np.count_nonzero(straight + bridged, axis=1) <= 1))
        self.assertTrue(np.all(np.count_nonzero(straight + bridged, axis=0) <= 1))
        with self.assertRaises(ValueError):
            water.compete(d, b[:, 0])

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
        wet = water.measure(system, inp)
        np.testing.assert_allclose(wet[:, :8], wet[:, 16:24])
        np.testing.assert_allclose(wet[-1], 0.0)
        self.assertGreater(wet[0, 0], 0)
        self.assertTrue(np.all(wet[:, 24:26].sum(1) <= wet[:, 8:10].sum(1) + 1e-8))
        rows = contacts.measure(system, inp)
        self.assertEqual(rows.shape, (3, 32))
        self.assertGreater(rows[0, 0:4].sum(), 0.0)
        np.testing.assert_array_equal(rows[-1], 0.0)
        np.testing.assert_allclose(rows[:1], contacts.measure(system, inp[:1]))
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        system.protein[:, :3] = system.protein[:, :3] @ rot + [8, 9, 1]
        system.box[0] = system.box[0] @ rot + [8, 9, 1]
        system.box[1] = np.abs(system.box[1] @ rot)
        np.testing.assert_allclose(
            water.measure(system, inp @ rot + [8, 9, 1]), wet, atol=1.0e-6
        )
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
