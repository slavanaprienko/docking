"""Synthetic tests for training-only decisions, diagnostics and replay contracts."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from research.quartz import bearing, funnel, nested

RILL = find_spec("docking.tributary._rill") is not None
GROTTO = find_spec("docking.rapids._grotto") is not None
SCIPY = find_spec("scipy") is not None


class Shortlists(unittest.TestCase):
    def test_only_one_representative_per_neighborhood(self):
        x = np.array([0.05, 0, 0.3, 2.30, 3.0, 5.5])
        d = (x[:, None] - x[None, :]) ** 2
        y = np.array([3, 8, 4, 2, 2, 1])
        np.testing.assert_array_equal(funnel.distinct(y, d), [1, 3, 5])
        np.testing.assert_array_equal(funnel.distinct(y, d, limit=2), [1, 3])
        # A tied score must preserve the order of candidates.
        np.testing.assert_array_equal(funnel.distinct(np.ones(6), d), [0, 3, 5])

    def test_verified_hits_accumulate_only_on_their_own_path(self):
        self.assertEqual(
            funnel.prefix_hits([0, 1, 0, 0, 0, 0, 0, 0, 1]).tolist(),
            [False, True, True, True, True, True, False, False, True],
        )
        self.assertEqual(funnel.closest([2, 1, 0], np.array([0.0, 1.0, 2.0]), 2), 1)

    def test_intersection_excludes_each_purge_set(self):
        t = SimpleNamespace(
            ids=list("abcdef"),
            folds=[
                (list("bcdf"), ["a"]),  # e is purged
                (list("acde"), ["b"]),  # f is purged
            ],
        )
        self.assertEqual(nested.split(t, (1, 2)), (["c", "d"], ["a", "b"]))
        for key in ((1, 1), (1, 6), (2, 1)):
            with self.assertRaises(ValueError):
                nested.split(t, key)
        t.folds[0] = (list("abcdf"), ["a"])
        with self.assertRaises(ValueError):
            nested.split(t, (1, 2))

    def test_rigid_registration_rejects_reflections(self):
        t = np.array([[0.0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
        proper = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        x = np.stack([t + 7, t @ proper + 8, t * np.array([-1.0, 1.0, 1.0])])
        centered, fitted = bearing.residual(x, t, [list(range(4))])
        self.assertLess(centered[0], 1e-6)
        self.assertGreater(centered[1], 1.0)
        self.assertLess(fitted[1], 1e-6)
        self.assertGreater(fitted[2], 0.1)
        swapped = t[[1, 0, 2, 3]]
        self.assertLess(
            bearing.residual(swapped[None], t, [[1, 0, 2, 3]])[0, 0], 1.0e-6
        )


@unittest.skipUnless(SCIPY, "requires SciPy")
class ListLoss(unittest.TestCase):
    def test_stable_probabilities_in_separate_queries(self):
        from research.quartz.lode import distribution

        p, ln = distribution(
            np.array([900.0, 900.0, -1000.0, -999.0]),
            np.array([0, 2]),
            np.array([0, 0, 1, 1]),
        )
        self.assertTrue(np.isfinite(ln).all())
        np.testing.assert_allclose(p[:2], [0.5, 0.5])
        self.assertAlmostEqual(p[2] + p[3], 1.0)

    def test_objective_and_gradient(self):
        from research.quartz.lode import Likelihood

        rng = np.random.default_rng(112)
        x = [rng.normal(size=(k, 4)) for k in (1, 4, 7)]
        y = [np.linspace(0.6, 4, len(a)) for a in x]
        loss = Likelihood.build(x, y, [1.0, 2.0, 1.0], 0.03)
        z = rng.normal(size=4)
        v = rng.normal(size=4)
        h = 0.002
        for m in (0.0, 0.75, 1.0):
            cost, grad = loss.objective(z, m)
            self.assertTrue(np.isfinite(cost))
            numeric = (
                loss.objective(z + h * v, m)[0] - loss.objective(z - h * v, m)[0]
            ) / (2 * h)
            self.assertAlmostEqual(float(grad @ v), float(numeric), delta=4e-4)
        with self.assertRaises(ValueError):
            loss.fit(None, 1.01)


@unittest.skipUnless(SCIPY and RILL, "requires SciPy and Rill")
class Predictions(unittest.TestCase):
    def test_each_search_gets_one_vote(self):
        from research.quartz.chorus import Chorus

        system = SimpleNamespace(symmetry=[[0, 1, 2]])
        origin = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        a = np.repeat(origin[None], 20, axis=0)
        b = np.stack([origin + 8.0])
        c = np.stack([origin + 8.05])
        parts = [(x, np.zeros(len(x))) for x in (a, b, c)]
        voting = Chorus(system, parts)
        self.assertEqual(voting.support.shape, (22, 3))
        self.assertAlmostEqual(voting.support[0, 0], 1.0)
        for method in ("trio", "chorus", "soloists", "accord"):
            self.assertIn(voting.choose(method), (20, 21))
        scale = Chorus(system, [(x, score + 7.0) for x, score in parts])
        np.testing.assert_allclose(voting.support, scale.support)
        with self.assertRaises(ValueError):
            Chorus(system, parts[:1])

    def test_occupying_the_same_volume_can_reverse_the_ligand(self):
        from research.quartz.gimbal import labels

        ref = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
        protein = np.array([[0.0, 2.9, 0.0], [8.0, 2.7, 0.0]])
        poses = np.stack([ref, ref[::-1]])
        y = labels(poses, ref, protein, [[0, 1, 2]])
        np.testing.assert_allclose(y[:, :2], 1.0, atol=1.0e-6)
        self.assertLess(y[1, 2], 0.5)
        self.assertLess(y[1, 3], 0.5)
        swapped = labels(poses, ref, protein, [[0, 1, 2], [2, 1, 0]])
        np.testing.assert_allclose(swapped, 1.0, atol=1.0e-6)

    def test_early_exit_needs_competing_support(self):
        from research.quartz import budgets

        def mock(second, d):
            return SimpleNamespace(
                d2=np.array([[0.0, d * d], [d * d, 0.0]]),
                expected=lambda *args: np.array([0.60, second]),
            )

        self.assertTrue(budgets.confident(mock(0.19, 4.0)))
        self.assertFalse(budgets.confident(mock(0.21, 4.0)))
        self.assertTrue(budgets.confident(mock(0.45, 0.75)))
        run = object.__new__(budgets.Run)
        run.modes = lambda name: mock(0.30, 3.0)
        self.assertEqual(run.resolve("tide"), "jade")
        self.assertEqual(run.resolve("relay"), "duet")
        with self.assertRaises(ValueError):
            run.resolve("typo")

    def test_holdout_cannot_appear_among_fitting_examples(self):
        from research.quartz import selector

        data = dict(
            x=np.zeros((3, 2)), xyz=np.zeros((3, 2, 3)), outer=np.array([1, 3, 3])
        )
        row = dict(rmsd=[1.3, 2.2, 4.2], fold=1)
        self.assertEqual(set(selector.slices(row, data, [3], ["a", "b"])), {1, 3})
        for bad in ([1, 3], [2, 3], []):
            with self.assertRaises(ValueError):
                selector.slices(row, data, bad, ["a", "b"])
        data["x"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            selector.slices(row, data, [3], ["a", "b"])

    def test_selector_coefficient_budget(self):
        from research.quartz.selector import choice

        self.assertEqual(
            choice(np.eye(2), ["a", "b"], dict(coefficients={"b": 1.0})), 1
        )
        with self.assertRaises(ValueError):
            choice(np.eye(2), ["a", "b"], dict(coefficients={"bad": 1.0}))
        with self.assertRaises(ValueError):
            choice(
                np.zeros((1, 321)),
                list(range(321)),
                dict(coefficients=dict.fromkeys(range(321), 0.0)),
            )

    def test_single_query_profile_data(self):
        from research.quartz import prism

        rng = np.random.default_rng(23)
        x = rng.normal(size=(6, 373)).astype("f")
        env = rng.normal(size=5).astype("f")
        for n, extra in prism.SCHEDULE.items():
            m = prism.design(x, env, n)
            self.assertEqual(m.shape, (6, 373 + extra))
            self.assertLess(m.shape[1] + 306, 1000)
            np.testing.assert_array_equal(m[:, :373], x)
            np.testing.assert_allclose(
                m, prism.design(x[::-1], env, n)[::-1], atol=2.0e-6
            )

    def test_timing_summary_requires_paired_rows(self):
        from research.quartz.clock import summarize

        x = [
            dict(id=i, profile=p, seconds=secs)
            for i in (1, 2)
            for p, secs in (("a", 1.0), ("jade", 3.0))
        ]
        args = ({"test": [1, 2]}, ["a", "jade"])
        s = summarize(x, *args)["test"]
        self.assertEqual(s["a"]["ratio_interval"], [3.0, 3.0])
        for wrong in (x[:-1], x + x[:1]):
            with self.assertRaises(ValueError):
                summarize(wrong, *args)


@unittest.skipUnless(SCIPY and RILL and GROTTO, "requires SciPy, Rill and Grotto")
class Atoms(unittest.TestCase):
    def test_one_permutation_for_the_entire_ligand(self):
        from research.quartz import mica

        target = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        orders = [[0, 1], [1, 0]]
        xyz = np.stack([target[::-1], target[[0, 0]]])
        y = mica.atom_targets(xyz, target, orders)
        np.testing.assert_allclose(y[0], 1.0)
        self.assertLess(y[1, :, 0].mean(), 0.7)
        self.assertEqual(mica.WIDTH, 300)
        self.assertEqual(
            set().union(*(set(mica.columns(i)) for i in range(6))),
            set(range(mica.WIDTH)),
        )

    def test_local_terms_are_centered_within_one_input(self):
        from research.quartz import mineral

        rng = np.random.default_rng(1)
        x = rng.normal(size=(10, 5, 104)).astype("f")
        types = np.arange(5)
        beta = rng.normal(size=(300, 2))
        atom = mineral.contributions(x, types, beta)
        np.testing.assert_allclose(atom.mean(0), 0.0, atol=1.0e-10)
        with self.assertRaises(ValueError):
            mineral.contributions(x, types, beta[:-1])


if __name__ == "__main__":
    unittest.main()
