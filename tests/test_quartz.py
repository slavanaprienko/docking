"""Synthetic tests for training-only decisions, diagnostics and replay contracts."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from research.quartz import bearing, funnel, nested

RILL = find_spec("docking.tributary._rill") is not None
GROTTO = find_spec("docking.rapids._grotto") is not None
SCIPY = find_spec("scipy") is not None


class Shortlists(unittest.TestCase):
    def test_list_arms_cannot_exchange_first_candidates(self):
        from research.quartz.witness import lists

        row = dict(
            poses=8,
            table={"score": [0, 1, 2, 3], "support": [1, 3, 2, 0], "distinct": [1, 3]},
        )
        self.assertEqual(lists(row)["moved_distinct"], [5, 7])
        for bad in ([1, 1], [1, 4], [0, 1], []):
            row["table"]["distinct"] = bad
            with self.assertRaises(ValueError):
                lists(row)

    def test_release_gate_requires_both_accuracy_measures(self):
        from research.quartz.verify import qualify

        c = dict(
            group=0.63,
            hits=1972,
            within_1=760,
            versus_jade={"interval": [0.01, 0.12]},
            folds=[{"delta": 0.04}] * 4 + [{"delta": -0.02}],
        )
        redock = dict(versus_jade={"group_difference": -0.02})
        self.assertTrue(qualify(dict(cross=c, redock=redock)))
        for key, value in (
            ("group", 0.6299),
            ("hits", 1971),
            ("within_1", 759),
            ("versus_jade", {"interval": [0.0, 0.1]}),
            ("folds", [{"delta": 0.2}] * 3 + [{"delta": 0.0}] * 2),
        ):
            self.assertFalse(qualify(dict(cross={**c, key: value}, redock=redock)))
        self.assertFalse(
            qualify(
                dict(cross=c, redock=dict(versus_jade={"group_difference": -0.021}))
            )
        )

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
    def test_fan_filters_before_motion_and_reports_rank(self):
        from research.quartz import fan
        from docking.rapids import ford
        from rdkit import Chem
        import io

        points = np.repeat(np.arange(9, dtype=float).reshape(1, 3, 3), 4, axis=0)
        points[:, :, 0] += np.array([0.0, 1.0, 2.25, 6.5])[:, None]
        modes = ford.Modes(
            points,
            np.arange(4),
            np.array([0.0, -4.0, -5.0, -6.0]),
            ford.pair_distances(points, [[0, 1, 2]]),
        )
        self.assertEqual(fan.choices(modes), [0, 2, 3])
        self.assertEqual(fan.choices(modes, "score", 3), [0, 1, 2])
        self.assertEqual(fan.choices(modes, "distinct", 1), [0])
        for n in (True, 0, 10):
            with self.assertRaises(ValueError):
                fan.choices(modes, "distinct", n)
        for na, nb in ((372, 306), (373, 305)):
            with self.assertRaises(ValueError):
                fan.Fan(np.zeros(na), np.zeros(nb))
        mol = Chem.MolFromSmiles("CCO")
        mol.AddConformer(Chem.Conformer(3))
        result = fan.records(mol, points)
        saved = list(Chem.ForwardSDMolSupplier(io.BytesIO(result.encode())))
        self.assertEqual([m.GetProp("rank") for m in saved], ["1", "2", "3", "4"])
        self.assertEqual({m.GetProp("engine") for m in saved}, {"fan"})
        self.assertEqual({Chem.MolToSmiles(m) for m in saved}, {"CCO"})

    def test_fan_reproduces_jade_on_the_same_energy_and_conformer(self):
        from test_tributary import sample
        from docking.tributary import chemistry, observables
        from docking.rapids import jade, cairn
        from research.quartz import fan

        system = chemistry.prepare(*sample())
        pocket = system.native()
        pool = pocket.search(seed=17, breadth=10, rounds=2, limit=12, spacing=0.58)
        raw, _ = observables.measure(pocket, pool)
        rng = np.random.default_rng(51)
        score = rng.normal(size=373) * 0.2
        force = rng.normal(size=306) * 0.01
        positions = pool["xyz"]
        expected, _ = jade.decide(
            system, positions, raw, score, force, "local", hydrogens=True
        )
        model = fan.Fan(score, force)
        result = model.place(system, positions, cairn.reduce_pairs(raw))
        np.testing.assert_array_equal(result[0], expected)

    def test_pairwise_challenge_keeps_ties_and_respects_limits(self):
        from research.quartz.duel import decision, pairs, estimate

        x = np.array([[0.8, 3.0], [0.8, 3.0], [0.6, 4.0]])
        names = ["clearance", "support"]
        w = {"intercept": 0.0, "clearance": 0.0, "support": 1.0}
        self.assertEqual(decision(x, names, w, "second"), 0)
        self.assertEqual(decision(x, names, w, "tack"), 2)
        self.assertEqual(decision(x + 10, names, w, "duel"), 2)
        _, y = pairs(x, np.array([1.0, 2.5, 1.0]), 0)
        np.testing.assert_array_equal(y, [-1, -1])
        contrast = np.array([[1.0, -2.0], [1.0, 0.7], [1.0, 0.0]])
        for model in ("tack", "duel"):
            fit = estimate(contrast, np.array([-1.0, 1.0, 0.0]), np.ones(3), model)
            self.assertGreater(fit[1], 0.0)
        with self.assertRaises(ValueError):
            estimate(contrast, np.zeros(3), np.ones(3), "second")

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


EVIDENCE = Path(__file__).resolve().parents[1] / "research" / "quartz" / "evidence"


@unittest.skipUnless((EVIDENCE / "fan.json").is_file(), "Requires the study reports")
class StudyEvidence(unittest.TestCase):
    def test_shortlist_pairings_cannot_be_swapped(self):
        from research.quartz import verify

        folds = verify.load(EVIDENCE / "folds.json")
        paired = verify.load(EVIDENCE / "paired.json")
        coverage = verify.load(EVIDENCE / "coverage.json")
        verify.check_pairs(folds, coverage, paired)
        counts = paired["counts"]
        col = counts["columns"].index("moved_score_to_moved_distinct")
        counts["cross"][0][col] += 1
        with self.assertRaises(ValueError):
            verify.check_pairs(folds, coverage, paired)

    def test_replay_requires_all_first_poses_and_a_matched_timing_panel(self):
        from research.quartz import verify

        timing = verify.load(EVIDENCE / "timing.json")
        fan = verify.load(EVIDENCE / "fan.json")
        coverage = verify.load(EVIDENCE / "coverage.json")
        verify.check_fan(coverage, timing, fan)
        for replacement in [
            {"pool": "other"},
            {"first_identical": 4468},
            {"matched_sdf": 749},
        ]:
            with self.assertRaises(ValueError):
                verify.check_fan(coverage, timing, fan | replacement)


if __name__ == "__main__":
    unittest.main()
