"""Regression tests for precision ranking, model integrity and shortlist stability."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmarks.pose_ranking.archive import predict as search
from fixed_dock.receptor import pocket_center

from . import refine_precision, reuse_receptor
from ._field import coefficients as fit_contrast, contrast
from .precision import coefficients, _scaled, _references
from .rigid._native import native_path
from .test_refine import ARCHIVE, ROOT, synthetic

DATA = ROOT / "benchmarks"
WEIGHTS = DATA / "weights" / "refinement"


class ModelTests(unittest.TestCase):
    def test_weight_file_and_order_are_checked_each_time(self):
        source = (WEIGHTS / "physics.json").read_text()
        weights = coefficients(WEIGHTS)
        self.assertEqual(weights.shape, (890,))
        self.assertFalse(weights.flags.writeable)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "physics.json"
            path.write_text(source)
            np.testing.assert_array_equal(weights, coefficients(path.parent))
            for key, value in (("width", 889), ("feature_sha256", "invalid"),
                               ("coefficients", [0]), ("coefficients", ["1"] * 890),
                               ("coefficients", [float("inf")] * 890)):
                spec = json.loads(source)
                spec[key] = value
                path.write_text(json.dumps(spec))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    coefficients(path.parent)
            path.write_bytes(b" " * 65537)
            with self.assertRaisesRegex(ValueError, "Oversized"):
                coefficients(path.parent)

    def test_scaling_and_undersized_pool(self):
        np.testing.assert_array_equal(_scaled(np.ones(20)), np.zeros(20))
        self.assertAlmostEqual(_scaled(np.r_[np.zeros(20), 3.])[-1], 2.5)
        with self.assertRaises(ValueError):
            _scaled(np.array([np.nan]))
        self.assertEqual(_references(None, {}), ([], []))
        data = synthetic()
        result = refine_precision(None, None, data, WEIGHTS, None, modes=2)
        np.testing.assert_array_equal(result.indices, [3, 2])
        np.testing.assert_array_equal(result.xyz, result.input_xyz)
        self.assertEqual(result.diagnostics["fallback"], "fewer_than_24_modes")
        for options in ({"modes": 10}, {"threads": 0}, {"threads": True}):
            with self.assertRaises(ValueError):
                refine_precision(None, None, data, WEIGHTS, None, **options)

    def test_local_fit_matches_weighted_primal_regression(self):
        # Unequal numbers of redocks should not give one ligand more influence.
        rng = np.random.default_rng(906)
        support = rng.normal(size=(10, 7))
        query = rng.normal(size=(4, 7))
        diff, weight, groups, static = contrast([3, 7], [2., 1.])
        np.testing.assert_allclose(np.bincount(groups, weight), [2/3, 1/3])
        np.testing.assert_allclose(static @ support, (2 * support[0] + support[3]) / 3)
        design = diff @ support
        primal = np.linalg.solve(design.T @ (weight[:, None] * design) + .12 * np.eye(7),
                                 design.T @ weight)
        gram = np.vstack([support, query]) @ support.T
        dual = fit_contrast(gram, diff, weight)
        np.testing.assert_allclose(gram[10:] @ dual, query @ primal, atol=1.e-12, rtol=1.e-12)
        # Only observed poses and their redocks enter the fitted coefficient vector.
        np.testing.assert_array_equal(dual, fit_contrast(gram[:10], diff, weight))


@unittest.skipUnless(ARCHIVE.is_file(), "Build with FIXED_DOCK_BUILD_POSE_REFINER=ON")
class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = native_path(None, ARCHIVE.resolve())
        except ValueError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.receptor = DATA / "structures" / "3MXF.cif"
        cls.ligand = DATA / "components" / "AZM.cif"
        center = pocket_center(cls.receptor, "A", None, "B", None)
        cls.pool = search(ARCHIVE, cls.receptor, cls.ligand, center, [20.] * 3, chain="A",
                          ranker=DATA / "weights/pose-pool.fdpose")

    def rank(self, pool, **options):
        return refine_precision(self.receptor, self.ligand, pool, WEIGHTS, self.native,
                                chain="A", **options)

    def test_prefix_does_not_depend_on_modes_threads_or_cache(self):
        full = self.rank(self.pool, modes=9)
        self.assertIsNone(full.diagnostics["fallback"])
        self.assertEqual(full.diagnostics["order"], full.diagnostics["unassisted_order"])
        self.assertEqual(len(set(full.diagnostics["order"])), 24)
        with reuse_receptor():
            for count in (1, 4):
                partial = self.rank(self.pool, modes=count, threads=2)
                for attr in ("indices", "input_xyz", "xyz", "input_energy"):
                    np.testing.assert_array_equal(getattr(partial, attr), getattr(full, attr)[:count])
        np.testing.assert_array_equal(full.input_xyz, self.pool["poses_A"][full.indices])
        movement = np.sqrt(np.square(full.xyz - full.input_xyz).sum(axis=-1).mean(axis=1))
        self.assertLessEqual(movement.max(), .850001)
        np.testing.assert_allclose(movement, full.diagnostics["displacement_A"], atol=1.e-7)

    def test_archive_mismatch_is_rejected(self):
        modified = dict(self.pool, ranked_indices=self.pool["ranked_indices"][::-1])
        with self.assertRaisesRegex(ValueError, "ranking replay"):
            self.rank(modified)


if __name__ == "__main__":
    unittest.main()
