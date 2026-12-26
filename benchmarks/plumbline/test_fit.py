"""Training invariants and checks that the reported metric matches the frozen panel."""

from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import check_grad

from benchmarks.box.report import read as verify_row
from benchmarks.pareto.study import read
from benchmarks.trim.ledger import load_controls
from docking.plumbline.basis import Terms
from .compare import CONTROLS, registration
from .contrast import compare
from .fit import Batch, fit, objective, subset, target
from .forces import projected_forces
from .generate import roster
from .population import batch


class Fit(unittest.TestCase):
    def test_physical_equation_is_separate_from_search_context(self):
        from docking.plumbline.model import Score
        from .decompose import partitions

        weights = Path(__file__).parent / "weights"
        model = Score.load(weights / "nacre.json")
        names = tuple(model.weights)
        splits = partitions(names)
        self.assertFalse(set(splits["context"]) & set(splits["physical"]))
        self.assertEqual(set(splits["context"]) | set(splits["physical"]), set(names))
        self.assertFalse(any(n.startswith("box.") for n in splits["no_box_signal"]))
        self.assertFalse(any(n.startswith("wake.") for n in splits["no_vote_signal"]))
        with self.assertRaises(ValueError):
            partitions((*names, "site.unregistered_term"))

    def test_exported_dory_uses_only_registered_terms(self):
        import json
        from tempfile import TemporaryDirectory

        from docking.plumbline.model import Score
        from docking.plumbline.rank import parameter_count
        from .calibration import PANEL, export_dory

        values = np.arange(16.0)
        record = dict(
            weights=dict(zip(PANEL, values.tolist(), strict=True)), parameters=16
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_dory(out, record, 123)
            model = Score.load(out / "dory.json")
            report = json.loads((out / "dory.run.json").read_text())
            self.assertEqual(report["limit"], 123)
            self.assertNotIn("weights", report)
            self.assertEqual(parameter_count(model), 16)
            names = ("box.central",) + PANEL[::-1] + ("shape.shape",)
            x = np.arange(54.0).reshape(3, 18)
            np.testing.assert_allclose(model(Terms(names, x)), x[:, -2:0:-1] @ values)
            with self.assertRaises(ValueError):
                export_dory(out, dict(record, parameters=15), 123)

    def test_voting_fit_matches_runtime_and_finite_differences(self):
        from docking.plumbline.basins import Basins
        from docking.plumbline.rank import RULES
        from .foresail import profile, loss, landscape

        rng = np.random.default_rng(139)
        rule = RULES["mode"]
        z = profile(rule)
        n = 7
        basins = Basins(rng.normal(size=(n, 5, 3)), rng.normal(size=n), limit=128)
        scores = basins.scores[basins.ids]
        scores = scores - scores.max()
        d2 = basins.distance2
        votes, _ = landscape(z, scores[None], d2[None])
        expected = basins.free_energy(rule)[basins.ids]
        np.testing.assert_allclose(
            votes[0] - votes.min(), (expected - expected.min()) / rule.temperature
        )
        padded = np.r_[scores, -np.inf][None]
        examples = padded, np.pad(d2, ((0, 1), (0, 1)))[None], -rng.random(padded.shape)

        def fun(a):
            return loss(a, examples, 3.0, z, 0.01)

        self.assertLess(check_grad(lambda a: fun(a)[0], lambda a: fun(a)[1], z), 1e-6)

    def test_equal_weights_do_not_require_pose_labels(self):
        from .calibration import PANEL, signed_scale, subset as inputs

        spread = np.arange(1, 17, dtype=float)
        weights = signed_scale(spread, PANEL)
        np.testing.assert_allclose(abs(weights * spread), 1.0)
        self.assertLess(weights[PANEL.index("site.buried_charge")], 0)
        self.assertGreater(weights[PANEL.index("site.buried_hbond")], 0)
        batch = Batch(
            np.zeros((2, 2, 16)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            PANEL,
            [{"split": "train"}, {"split": "valid"}],
            {},
        )
        with self.assertRaises(ValueError):
            inputs(batch, 2, PANEL)
        self.assertEqual(len(inputs(batch, 1, PANEL)), 1)

    def test_regatta_matches_runtime_basin_vote_and_gradient(self):
        from docking.plumbline.basins import Basins
        from docking.plumbline.rank import RULES
        from .regatta import voted, pennant
        from scipy.special import softmax

        rng = np.random.default_rng(7)
        rmsd = np.array([[0.5, 2.1, 3.0, 4.0], [1.0, 2.4, np.inf, np.inf]])
        logp, influence, mask = target(rmsd, ["A", "B"], 0.5, 1.6)
        x = rng.normal(size=(8, 4))
        prior = rng.normal(size=4)
        z = rng.normal(size=4)
        rule = RULES["mode"]
        logits = (x @ z).reshape(mask.shape)
        kernel = np.zeros((2, 4, 4))
        duplicates = np.ones(mask.shape)
        for i, row in enumerate(mask):
            m = int(row.sum())
            b = Basins(rng.normal(size=(m, 4, 3)), logits[i, row], limit=m)
            order = np.argsort(b.ids)
            d2 = b.distance2[order][:, order]
            kernel[i, :m, :m] = np.exp(-0.5 * d2 / rule.width**2)
            duplicates[i, :m] = (
                np.exp(-0.5 * d2 / rule.duplicate**2).sum(0) ** rule.attenuation
            )
            expected = softmax(b.free_energy(rule) / rule.temperature)
            mass = np.exp(logits[i, row] / rule.temperature) / duplicates[i, row]
            result = softmax(
                (1 - rule.fraction) * logits[i, row] / rule.temperature
                + rule.fraction * np.log(kernel[i, :m, :m] @ mass)
            )
            np.testing.assert_allclose(result, expected)
        for marginal, targets in (
            (0.0, None),
            (0.7, None),
            (0.95, None),
            (0.90, pennant(rmsd, kernel)),
        ):

            def value(v):
                return voted(
                    v,
                    x=x,
                    kernel=kernel,
                    duplicates=duplicates,
                    mask=mask,
                    influence=influence,
                    logp=logp,
                    rule=rule,
                    marginal=marginal,
                    prior=prior,
                    targets=targets,
                    ridge=0.075,
                )

            self.assertLess(
                check_grad(lambda v: value(v)[0], lambda v: value(v)[1], z), 3.0e-6
            )

    def test_flexible_force_projection_matches_solver(self):
        from rdkit import Chem
        from docking.refine import shearwater
        from docking.plumbline.leeway import NAMES

        rng = np.random.default_rng(13)
        graph = Chem.MolFromSmiles("CCCOC")
        x = rng.normal(size=(3, 5, 3))
        values = rng.normal(scale=0.001, size=(*x.shape, len(NAMES)))
        j = shearwater.frame(x, shearwater.joints(graph))
        weights = rng.normal(size=len(NAMES))
        changes = shearwater.solve(j, values @ weights, stiffness=10.0, max_turn=0.25)
        np.testing.assert_allclose(
            projected_forces(graph, x, values) @ weights,
            (j @ changes[..., None])[..., 0],
            atol=1.0e-10,
        )

    def test_gradient_with_sampled_tail_and_different_lengths(self):
        rng = np.random.default_rng(23)
        rmsd = np.array([[0.4, 2.1, 3.0, 5.0], [2.0, 2.4, np.inf, np.inf]])
        logp, influence, mask = target(rmsd, ["A", "B"], 0.5, 1.6)
        x = rng.normal(size=(8, 4))
        mass = np.array([[0.0, 0.0, 2.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
        for marginal in (0.0, 0.6, 0.95):

            def value(z):
                return objective(
                    z,
                    x=x,
                    logp=logp,
                    influence=influence,
                    mask=mask,
                    ridge=0.12,
                    marginal=marginal,
                    log_mass=mass,
                )

            self.assertLess(
                check_grad(
                    lambda z: value(z)[0], lambda z: value(z)[1], rng.normal(size=4)
                ),
                3.0e-6,
            )

    def test_tail_mass_and_fixed_seed(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(100, 2))
        rmsd = rng.random(100)
        for prior in (None, -x[:, 1]):
            ids, log_mass = subset("a", x, rmsd, 24, prior)
            self.assertEqual(len(set(ids)), 24)
            self.assertIn(rmsd.argmin(), ids)
            self.assertIn(x[:, 0].argmin(), ids)
            if prior is not None:
                self.assertIn(prior.argmax(), ids)
            self.assertAlmostEqual(np.exp(log_mass).sum(), len(x))
            np.testing.assert_array_equal(ids, subset("a", x, rmsd, 24, prior)[0])
        with self.assertRaises(ValueError):
            subset("a", x, rmsd, 7)

    def test_synthetic_fit_and_absolute_export(self):
        rng = np.random.default_rng(119)
        x = rng.normal(size=(50, 12, 3)).astype(np.float32)
        y = 1.6 - 0.4 * x[:, :, 0] + 0.4 * x[:, :, 1]
        rows = [{"family": str(i % 9), "split": "train"} for i in range(len(x))]
        names = ("site.unique_hbond", "site.buried_charge", "native.energy")
        data = Batch(x, y, np.zeros(y.shape), names, rows, {})
        model, stats = fit(
            data,
            "full",
            ridge=0.03,
            balance=0.45,
            width=1.6,
            marginal=0.55,
            use_box=True,
            steps=80,
        )
        self.assertEqual(stats["parameters"], 3)
        self.assertGreater(model.weights[names[0]], 0.0)
        self.assertLess(model.weights[names[1]], 0.0)
        self.assertLessEqual(model.weights[names[2]], 0.0)
        scores = model(Terms(names, x.reshape(-1, 3))).reshape(y.shape)
        self.assertGreater(np.mean(scores.argmax(1) == y.argmin(1)), 0.85)

    def test_validation_cannot_enter_population_fit(self):
        term = Terms(("population.energy",), np.array([[-1.0], [1.0]]))
        with self.assertRaises(ValueError):
            batch([{"split": "valid"}], [(term, np.array([0.5, 3.0]))])

    def test_roster(self):
        rows = roster()
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "valid"]
        self.assertEqual((len(rows), len(train), len(val)), (44628, 32663, 11965))
        self.assertFalse({r["family"] for r in train} & {r["family"] for r in val})


class Verification(unittest.TestCase):
    def test_physical_failures_against_a_frozen_control(self):
        from .changes import paired

        path = Path(__file__).parent / "evidence/fairway.csv.gz"
        row = paired([path], "GNINA default", "reach/first", family="PoseBusters")
        self.assertEqual(row["n"], 308)
        self.assertEqual(row["categories"]["GNINA default"]["valid"], 199)
        self.assertEqual(row["categories"]["reach/first"]["valid"], 172)
        self.assertEqual(row["categories"]["reach/first"]["cofactor_involved"], 30)
        self.assertEqual(sum(row["transitions"].values()), 308)
        self.assertEqual(sum(row["gains"].values()) - sum(row["losses"].values()), -27)

    def test_one_pose_endpoint(self):
        from .changes import event

        base = dict(
            rmsd="2", pose="0" * 64, checks="1" * 20, near="1", hit="1", error=""
        )
        self.assertTrue(verify_row(base).hit)
        self.assertEqual(event(base), "valid")
        self.assertEqual(event(dict(base, rmsd="2.01", near="0", hit="0")), "outside")
        self.assertEqual(
            event(dict(base, checks="1" * 13 + "0" + "1" * 6, hit="0")),
            "strain_only",
        )
        self.assertEqual(
            event(dict(base, checks="1" * 14 + "00" + "1" * 4, hit="0")),
            "cofactor_involved",
        )
        self.assertFalse(verify_row(dict(base, checks="0" + "1" * 19, hit="0")).hit)
        self.assertFalse(verify_row(dict(base, rmsd="2.0001", near="0", hit="0")).hit)
        with self.assertRaises(ValueError):
            verify_row(dict(base, checks="1" * 19))
        with self.assertRaises(ValueError):
            verify_row(dict(base, rmsd="2.1"))
        self.assertFalse(
            verify_row(
                dict(base, rmsd="", pose="", error="inference", near="0", hit="0")
            ).hit
        )

    def test_control_panels(self):
        cases = registration()
        baseline = load_controls(read(CONTROLS), cases)
        self.assertEqual(len(cases), 2772)
        self.assertEqual(
            sum(
                all(m[k].seconds is not None for m in baseline.values()) for k in cases
            ),
            2766,
        )
        self.assertEqual(
            {k: sum(x.hit for x in m.values()) for k, m in baseline.items()},
            {
                "AutoDock Vina": 665,
                "QuickVina 2": 644,
                "smina": 675,
                "GNINA default": 1063,
                "GNINA fast": 976,
            },
        )

    def test_paired_denominator_and_grouping(self):
        left = {i: ({"family": int(i >= 3)}, i == 3) for i in range(4)}
        right = {i: (info, i < 2) for i, (info, _) in left.items()}
        record = compare(left, right, repeats=100)
        self.assertEqual(record["pp"], 25.0)
        self.assertLess(record["mean_group_pp"], 0.0)
        with self.assertRaises(ValueError):
            compare(left, {k: v for k, v in right.items() if k < 3})


if __name__ == "__main__":
    unittest.main()
