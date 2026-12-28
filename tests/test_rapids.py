"""Synthetic checks for the accuracy-oriented CPU models. Never require study data."""

from dataclasses import replace
import unittest

import numpy as np
from rdkit import Chem

from test_tributary import sample
from docking.tributary import chemistry, eddy
from docking.rapids.sluice import Clearance, metric, project, cap


class StericTests(unittest.TestCase):
    def test_metric_projection_keeps_orthogonal_free_motion(self):
        h = np.diag([1.0, 2.0, 4.0])
        a = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        gap = np.array([1.0, -1.0])
        step = project(h, a, gap)
        np.testing.assert_allclose(step, [2 / 3, 1 / 3, 0])
        self.assertTrue(np.all(a @ step >= gap - 1.0e-10))
        self.assertFalse(project(h, np.zeros((1, 3)), [1.0]).any())

    def test_clashes_bonds_and_rotation(self):
        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        # Deliberate oxygen-carbon contact at 2.25 angstrom.
        rec = s.protein[:1].copy()
        rec[0, :3] = x[0] + np.array([-2.25, 0.0, 0.0])
        s = replace(s, protein=rec)
        c = Clearance(s)
        self.assertLess(c.gap(x), 0.75)
        y = c.retract(x, 0.80)
        self.assertGreater(c.gap(y), 0.79)
        dist = Chem.GetDistanceMatrix(s.mol)

        def lengths(v):
            return np.linalg.norm(v[:, None] - v[None, :], axis=2)[dist <= 2]

        np.testing.assert_allclose(lengths(x), lengths(y), atol=1e-10)
        np.testing.assert_allclose(x, s.ligand[:, :3])
        angle = eddy.rotation(np.array([0.21, 0.54, -0.65]))

        def move(v):
            return v @ angle + np.array([31.0, 54.0, -77.0])

        shifted = rec.copy()
        shifted[:, :3] = move(rec[:, :3])
        rot = replace(s, protein=shifted, box=np.stack([move(s.box[0]), s.box[1]]))
        np.testing.assert_allclose(
            Clearance(rot).retract(move(x), 0.8), move(y), atol=1e-9
        )

    def test_cap_limits_translation_and_turn(self):
        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        j = eddy.jacobian(x, s.hinges)
        h = metric(j)
        self.assertGreater(np.linalg.eigvalsh(h).min(), 0.0)
        delta = cap(j, np.ones(len(h)))
        self.assertLessEqual(np.max(np.abs(delta[3:])), 0.320001)
        self.assertLessEqual(
            np.linalg.norm((j @ delta).reshape(-1, 3), axis=1).max(), 0.650001
        )
        s.protein[:, :3] += 50.0
        np.testing.assert_array_equal(Clearance(s).retract(x), x)
