"""Analytical and end-to-end control checks. No evaluation data are required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from benchmarks.plumbline.fit import target
from benchmarks.plumbline.regatta import pennant
from docking.plumbline.rank import rule
from . import fields, fit, predict, sample, shunt


def environment():
    data = dict(
        charge=np.array([[0, 0.32, 0.48], [0, -0.32, -0.48]]),
        xyz=np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 1.0]]),
        side=np.array([True, False]),
        density=np.array([20.0, 30.0]),
        available=True,
    )
    for suffix in fields.GEOMETRY:
        data[suffix + "_h"] = np.array([[1.0, 0.0, 0.0]])
        data[suffix + "_p"] = np.zeros((1, 3))
        data[suffix + "_s"] = np.array([[False, True]])
        data[suffix + "_a"] = np.array([[2.0, 1.0, 1.0]])
        data[suffix + "_as"] = np.array([[True, False]])
    return data


def coefficients(contact):
    return {
        k: dict(
            refit=refit,
            groups=parts,
            parameters=498 + len(fields.names(parts)),
            deltas=dict.fromkeys(
                (*contact, *fields.names(parts)) if refit else fields.names(parts), 0.0
            ),
        )
        for k, (refit, parts) in fit.FITS.items()
    }


class Fields(TestCase):
    def test_ligand_charges_and_conformer_independence(self):
        graph = Chem.MolFromSmiles("CC(=O)[O-]")
        first = fields.probe(graph)
        self.assertFalse(first.fallback)
        np.testing.assert_allclose(first.formal, [0, 0, -0.5, -0.5])
        self.assertAlmostEqual(first.partial.sum(), -1.0)
        graph.AddConformer(Chem.Conformer(graph.GetNumAtoms()))
        before = graph.GetConformer().GetPositions().copy()
        second = fields.probe(graph)
        np.testing.assert_array_equal(first.partial, second.partial)
        np.testing.assert_array_equal(graph.GetConformer().GetPositions(), before)
        with self.assertRaises(ValueError):
            fields.probe(Chem.AddHs(graph))

    def test_electric_derivative_and_range(self):
        distance = np.array([0.6, 1.59, 2.5, 4.0, 7.2, 8.6, 10.0])
        for cutoff in (5.0, 9.0):
            _, d = fields.screened(distance, cutoff)
            numerical = (
                fields.screened(distance - 1e-5, cutoff)[0]
                - fields.screened(distance + 1e-5, cutoff)[0]
            ) / 2e-5
            np.testing.assert_allclose(d, numerical, atol=1e-9)
            potential, gradient = fields.screened(np.array([cutoff]), cutoff)
            self.assertEqual(potential[0], 0)
            self.assertEqual(gradient[0], 0)

    def test_consistent_rotation_translation_and_chunking(self):
        data = environment()
        p = fields.probe(Chem.MolFromSmiles("CNCOC"))
        poses = np.random.default_rng(12).normal(size=(536, 5, 3)) + 1.2
        ref, av = fields.measurements(data, p, poses)
        self.assertTrue(all(av.values()))
        np.testing.assert_allclose(
            ref["titrate"] - ref["amber"], ref["shift"], atol=1e-6
        )
        self.assertEqual(sum(t.shape[1] for t in ref.values()), 79)
        rot = Rotation.from_rotvec([0.4, -1.3, 0.2]).as_matrix()

        def rotate(x):
            return x @ rot + np.array([5.0, 12.0, -5.0])

        for k in data:
            if k == "xyz" or k.endswith(("_p", "_h", "_a")):
                data[k] = rotate(data[k])
        transformed, _ = fields.measurements(data, p, rotate(poses[::-1]))
        for k, x in ref.items():
            np.testing.assert_allclose(
                x, transformed[k][::-1], atol=1.0e-6, rtol=1.0e-6
            )

    def test_directional_donor_and_missing_fallback(self):
        data = environment()
        p = fields.probe(Chem.MolFromSmiles("O=C"))
        poses = np.array(
            [[[2.92, 0.0, 0.0], [4.0, 0.0, 0.0]], [[-2.92, 0.0, 0.0], [-4.0, 0.0, 0.0]]]
        )
        del data["built_h"]
        data["available"] = False
        values, available = fields.measurements(data, p, poses)
        j = fields.HYDROGEN.index("donor_side")
        self.assertGreater(values["oriented"][0, j], 0.99)
        self.assertEqual(values["oriented"][1, j], 0)
        for k in ("titrate", "shift", "built"):
            self.assertFalse(available[k])
            self.assertFalse(values[k].any())
        self.assertTrue(available["amber"])
        self.assertFalse(values["ions"].any())


class Scoring(TestCase):
    def test_refitted_controls_and_substitutions_never_change_contact_weights(self):
        data = coefficients(("prior",))
        for key, groups in (
            (shunt.FULL, ("titrate", "flipped")),
            (shunt.SIMPLE, ("amber", "oriented")),
        ):
            coefs = data[key]["deltas"]
            coefs["prior"] = 7.0
            coefs[groups[0] + ".potential"] = 3.0
            coefs[groups[1] + ".donor_side"] = 2.0
        original = predict.compile_equations(data, ("prior",))
        eqs = shunt.equations(original)
        cols = fields.names(sample.PARTS)
        x = dict(
            score=np.ones(2),
            base=np.ones((2, 1)),
            supplied=np.ones(len(sample.PARTS), bool),
            field=np.zeros((2, len(cols))),
        )
        for name, value in (
            ("titrate.potential", 1),
            ("amber.potential", 2),
            ("flipped.donor_side", 10),
            ("oriented.donor_side", 20),
            ("built.donor_side", 30),
        ):
            x["field"][:, cols.index(name)] = value
        expected = {
            shunt.FULL: 23,
            shunt.SIMPLE: 46,
            "fixed": 26,
            "no_flips": 43,
            "initial_h": 63,
            "initial_both": 66,
            "simple_initial": 66,
            "without_charges": 20,
            "without_hydrogen": 3,
            "without_both": 0,
        }
        for name, extra in expected.items():
            y, failed = eqs[name].score(x)
            np.testing.assert_allclose(y, 8 + extra)
            self.assertFalse(failed)
        x["supplied"][sample.PARTS.index("titrate")] = False
        for name in (shunt.FULL, *shunt.SWAPS, *shunt.DISABLE):
            self.assertTrue(eqs[name].score(x)[1])
        self.assertFalse(eqs["simple_initial"].score(x)[1])
        with self.assertRaisesRegex(ValueError, "meaning"):
            shunt.route(original[shunt.FULL], ("built", "amber"))

    def test_refuse_a_label_from_the_wrong_split(self):
        with (
            TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "training"),
        ):
            fit.read(Path(tmp), dict(split="valid", pair="fake"), {})

    def test_extra_terms_swaps_and_fallback(self):
        data = coefficients(("prior",))
        data["combined"]["deltas"]["titrate.potential"] = 2.5
        data["combined"]["deltas"]["flipped.donor_side"] = 3.0
        data["recalibrated"]["deltas"]["prior"] = 5.0
        eqs = predict.compile_equations(data, ("prior",))
        arrays = dict(
            score=np.array([1.0, 2.0]),
            supplied=np.ones(7, bool),
            base=np.ones((2, 1)),
            field=np.zeros((2, 79)),
        )
        cols = fields.names(sample.PARTS)
        for k, v in [
            ("titrate.potential", 2.0),
            ("amber.potential", 1.0),
            ("flipped.donor_side", 1.0),
            ("oriented.donor_side", 0.5),
        ]:
            arrays["field"][:, cols.index(k)] = v
        for k, expected in dict(
            combined=8.0,
            fixed_charges=5.5,
            no_flips=6.5,
            initial_h=5.0,
            initial_both=2.5,
            recalibrated=5.0,
        ).items():
            score, fallen = eqs[k].score(arrays)
            np.testing.assert_allclose(score, arrays["score"] + expected)
            self.assertFalse(fallen)
        arrays["supplied"][sample.PARTS.index("titrate")] = False
        for k in ("combined", *predict.SUBSTITUTIONS):
            score, fallen = eqs[k].score(arrays)
            self.assertTrue(fallen)
            np.testing.assert_array_equal(score, arrays["score"])
        data["amber"]["deltas"]["alien"] = 0
        with self.assertRaises(ValueError):
            predict.compile_equations(data, ("prior",))

    def test_short_fit_can_find_a_planted_signal(self):
        data = fit.allocate(3, 11)
        x = data["x"]
        x[:, :2, 1] = [1.0, -1.0]
        y = data["y"]
        y[:, :2] = [1.0, 4.0]
        kernel = data["kernel"]
        kernel[:, :2, :2] = np.eye(2)
        logp, influence, mask = target(y, ["a", "b", "b"], 0.45, 1.6)
        common = dict(
            kernel=kernel,
            duplicates=data["duplicate"],
            mask=mask,
            influence=influence,
            logp=logp,
            rule=rule("mode"),
            marginal=fit.MARGIN,
            targets=pennant(y, kernel),
            ridge=fit.RIDGE,
        )
        result = fit.fit_one(
            data,
            ("control", *fields.names(("amber",))),
            SimpleNamespace(weights={}),
            common,
            ("amber",),
            False,
            20,
        )
        self.assertLess(result["loss"], result["start"] - 0.01)
        self.assertGreater(result["deltas"]["amber.potential"], 0.0)

    def test_original_meridian_pose_is_identical_for_zero_residuals(self):
        from docking.plumbline.engine import Input
        from docking.plumbline.test_plumbline import (
            AnalyticalTerms as X,
            RECEPTOR,
            LIGAND,
        )
        from benchmarks.plumbline.waterline import WEIGHTS, moves
        from .native import models

        X.setUpClass()
        case = Input(RECEPTOR, "A", LIGAND, X.graph, X.center, np.full(3, 20.0))
        w = models(WEIGHTS)
        # Ensure both a truncated voter set and the cofactor wall are exercised.
        random = np.random.default_rng(81)
        xyz = X.x[0] + random.normal(0, 0.8, (134, 1, 3))
        pool = dict(
            poses_A=xyz,
            native_energy=random.uniform(-0.7, 0.8, len(xyz)),
            ccd_names=X.names,
        )
        wall = random.exponential(0.1, len(xyz))
        baseline = w["lugsail"](case.features(pool, w["lugsail"])) - wall
        chosen, _, original = moves(case, xyz, baseline, w["astrolabe-force"])
        contact = tuple(w["lugsail"].weights)
        eqs = predict.compile_equations(coefficients(contact), contact)
        fields_for_case = environment()
        arrays = sample.design(case, pool, w, fields_for_case, wall)
        self.assertEqual(len(arrays["ids"]), 128)
        outcomes = predict.vote(case.graph, arrays, eqs)
        self.assertEqual(tuple(outcomes), predict.METHODS)
        for key, (idx, point, fallback) in outcomes.items():
            self.assertFalse(fallback, key)
            self.assertEqual(idx, chosen, key)
            np.testing.assert_array_equal(point, original, err_msg=key)
