"""End-to-end checks on ideal benzamidine in the bundled trypsin pocket."""

import unittest
from pathlib import Path
import numpy as np
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.physics import test_physics as fixture
from .ranking import features, Ranker
from .dock import dock
from .search import search


class LiveRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PhysicsTest.setUpClass()
        f = fixture.PhysicsTest
        cls.xyz = f.xyz
        cls.mol = heavy_graph(read_ccd(fixture.LIGAND)[0])
        cls.encoded = physics.encode(
            fixture.RECEPTOR,
            fixture.LIGAND,
            f.names,
            f.xyz,
            native=f.library,
            chain="A",
        )
        cls.ranker = Ranker(
            Path(__file__).resolve().parents[2] / "benchmarks/weights/contest"
        )

    def test_scores(self):
        row = features(self.encoded, fixture.LIGAND, self.xyz)
        scores = self.ranker.scores(row)
        np.testing.assert_allclose(scores, [1.70258534, 1.12507856], atol=1e-4)
        np.testing.assert_allclose(
            self.ranker.scores(row, prior=0), scores + 0.5 * np.log([1, 2]), atol=1e-6
        )

    def test_dock(self):
        center = self.xyz[0].mean(0)
        result = dock(
            self.mol,
            self.encoded,
            fixture.LIGAND,
            center,
            self.ranker,
            device="cpu",
            starts=24,
            steps=2,
            keep=9,
        )
        self.assertTrue(1 <= len(result.order) <= 9)
        np.testing.assert_array_equal(
            np.sort(result.order), np.arange(len(result.poses))
        )
        self.assertTrue(np.all(np.diff(result.scores[result.order]) <= 0))
        e, x = search(
            self.mol,
            self.encoded,
            center,
            device="cpu",
            starts=24,
            steps=2,
            return_all=True,
        )
        self.assertEqual(len(e), 24)
        np.testing.assert_allclose(result.poses[0], x[0])

    def test_shape_bank(self):
        from .conformers import conformers

        bank = conformers(self.mol, 4)
        self.assertGreater(len(bank), 1)
        np.testing.assert_array_equal(bank[0], self.mol.GetConformer().GetPositions())
        np.testing.assert_allclose(bank, conformers(self.mol, 4))
        with self.assertRaises(ValueError):
            search(
                self.mol,
                self.encoded,
                self.xyz[0].mean(0),
                device="cpu",
                shapes=bank[:, :-1],
                n=9,
            )

    def test_shuffled_batch_parity(self):
        row = features(self.encoded, fixture.LIGAND, self.xyz)
        for key in ("scalar", "pos"):
            row[key] = row[key][np.arange(71) % 2]
        rng = np.random.default_rng(17)
        expected = np.zeros(71)
        for _ in range(2):
            for ix in np.array_split(rng.permutation(71), 3):
                slate = dict(row, scalar=row["scalar"][ix], pos=row["pos"][ix])
                expected[ix] += self.ranker.scores(slate, prior=0) / 2
        np.testing.assert_allclose(self.ranker.pooled_scores(row), expected, atol=1e-5)
