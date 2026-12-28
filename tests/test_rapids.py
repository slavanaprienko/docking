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


class GrottoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from docking.rapids import _grotto
            from docking.tributary import _rill
        except ImportError as exc:
            raise unittest.SkipTest("Native extensions have not been built") from exc
        cls.module = _grotto
        cls.kernel = _rill

    def test_rotation_and_bounded_measures(self):
        from docking.rapids import cairn
        from docking.tributary.observables import measure
        from research.rapids.cairn import TRIALS

        system = chemistry.prepare(*sample())
        pocket = system.native()
        pool = pocket.search(seed=17, breadth=14, rounds=2, limit=7, spacing=0.65)
        poses = pool["xyz"]
        left = self.module.atom_channels(
            system.box, system.protein, system.ligand, system.edges, poses
        )
        self.assertEqual(len(self.module.names()), len(set(self.module.names())))
        self.assertEqual(left.shape, (len(poses), len(system.ligand), 104))
        spin = eddy.rotation(np.array([0.1, -0.26, -0.42]))
        protein = system.protein.copy()
        protein[:, :3] = protein[:, :3] @ spin
        right = self.module.atom_channels(
            system.box, protein, system.ligand, system.edges, poses @ spin
        )
        np.testing.assert_allclose(left, right, atol=2e-9)
        x, _ = measure(pocket, pool)
        extra = cairn.aggregate(left.astype("f"), system.ligand[:, 3].astype(int))
        for method in TRIALS:
            columns = cairn.transform(x, extra, method)
            self.assertEqual(len(columns), len(poses))
            self.assertLess(columns.shape[1] + eddy.WIDTH, 1000)
            self.assertTrue(np.isfinite(columns).all())

    def test_invalid_indices(self):
        s = chemistry.prepare(*sample())
        xyz = s.ligand[None, :, :3]
        bad = [*s.edges, []]
        with self.assertRaises(ValueError):
            self.module.atom_channels(s.box, s.protein, s.ligand, bad, xyz)
        with self.assertRaises(ValueError):
            self.module.atom_channels(
                s.box, s.protein, s.ligand, [[-1], *s.edges[1:]], xyz
            )
        with self.assertRaises(ValueError):
            self.module.atom_channels(
                s.box, s.protein, s.ligand, s.edges, xyz[:, :, :2]
            )

    def test_training_sufficient_statistics_skip_purge(self):
        from research.rapids.current import fold_equations
        from types import SimpleNamespace

        rows = SimpleNamespace(
            ids="abcdef",
            folds=[
                ("bcde", "a"),
                ("acde", "b"),
                ("abde", "c"),
                ("abce", "d"),
                ("abc", "ef"),
            ],
        )

        def sample_one(i):
            v = float(ord(i) - ord("a") + 1)
            return np.array([[v, 1]]), np.array([[v]]), np.ones(1), 1.0

        vals = fold_equations(rows, sample_one, 2)
        for k, (fit, _) in enumerate(rows.folds, 1):
            x = np.concatenate([sample_one(i)[0] for i in fit])
            np.testing.assert_allclose(vals[k][0], x.T @ x / len(x))
            np.testing.assert_allclose(vals[k][1], x.T @ x[:, :1] / len(x))

        def shifted(i):
            return sample_one("f" if i == "a" else i)

        other = fold_equations(rows, shifted, 2)
        np.testing.assert_array_equal(other[1][0], vals[1][0])
        self.assertFalse(np.array_equal(other[3][0], vals[3][0]))


class AgreementTests(unittest.TestCase):
    def test_identity_and_symmetry(self):
        from docking.rapids.ford import Modes, closest, pair_distances

        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        poses = np.stack(
            [x, x + np.array([0.2, 0.0, 0.3]), x + np.array([0.8, 0.5, 3.0]), x[::-1]]
        )
        perms = [list(range(len(x))), list(reversed(range(len(x))))]
        d = pair_distances(poses, perms)
        self.assertAlmostEqual(d[0, 3], 0.0)
        self.assertAlmostEqual(d[0, 1], 0.13)
        np.testing.assert_allclose(d, d.T, atol=1e-8)
        for j, p in enumerate(poses):
            _, trial = closest(p, poses, perms)
            np.testing.assert_allclose(trial, d[j], atol=1e-8)
        m = Modes.select(s, poses, np.array([1.0, 3.0, 2.0, 0.4]))
        self.assertEqual(m.indices[0], 1)
        self.assertAlmostEqual(m.weights().sum(), 1.0)
        with self.assertRaises(ValueError):
            Modes.select(s, poses, np.ones(3))
        one = Modes.select(s, poses[:1], np.array([0.3]))
        np.testing.assert_allclose(one.mean(s, 0), poses[0], atol=1e-9)

    def test_chain_retraction_preserves_local_distances(self):
        from docking.rapids.ford import Modes

        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        poses = np.stack([x, x @ eddy.rotation(np.array([0.15, -0.23, 0.4]))])
        m = Modes.select(s, poses, np.array([1.0, 0.95]))
        moved = m.mean(s, 0)
        pair_distance = Chem.GetDistanceMatrix(s.mol)

        def lengths(v):
            return np.linalg.norm(v[:, None] - v[None, :], axis=2)[pair_distance <= 2]

        np.testing.assert_allclose(lengths(moved), lengths(x), atol=1.0e-9)

    def test_model_guards(self):
        from research.rapids.loom import check_modes, checked_fits
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json

        terms = ["control-rarity-0.1-registered"]
        self.assertEqual(len(check_modes(terms)), 1)
        for bad in [
            [],
            terms * 2,
            ["reduced-hallucination-0.2-smooth"],
            ["reduced-raw-nan-mixed"],
        ]:
            with self.assertRaises(ValueError):
                check_modes(bad)
        with TemporaryDirectory() as root:
            folder = Path(root)
            training = SimpleNamespace(provenance=lambda: {"role": "train"})
            path = folder / "manifest.json"
            path.write_text(json.dumps(dict(data=training.provenance(), final=True)))
            with self.assertRaisesRegex(ValueError, "folded"):
                checked_fits(training, folder, terms)
