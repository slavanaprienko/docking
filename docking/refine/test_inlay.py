"""Checks for optional reference ligand scoring in Trim."""

import unittest

import numpy as np

from .inlay import Inlay


class InlayTest(unittest.TestCase):
    def test_shape_types_and_symmetry(self):
        ref = np.array([[0., 0., 1.], [3., 0., 1.]])
        model = Inlay(ref, [6, 8])
        poses = np.stack([ref, ref[::-1], ref + 12])
        scores = model.score(poses, [6, 8])
        self.assertEqual(scores[0], 1.)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        np.testing.assert_allclose(model.score(poses[:, ::-1], [8, 6]), scores)
        np.testing.assert_allclose(model.adjustment(poses, [6, 8]).sum(), 0., atol=1e-12)

    def test_chunking(self):
        rng = np.random.default_rng(16)
        model = Inlay(rng.normal(size=(48, 3)), [8] * 48)
        x = rng.normal(size=(128, 32, 3))
        np.testing.assert_allclose(model.score(x, [7] * 32),
                                   [model.score(row[None], [7] * 32)[0] for row in x])

    def test_rejects_invalid_input(self):
        for point in ([], [[np.nan, 0., 1.]], [[0., 1.]]):
            with self.assertRaises(ValueError):
                Inlay(point, [6])
        with self.assertRaises(ValueError):
            Inlay([[0, 0, 1]], [1])

    def test_pipeline_preserves_failures_and_order(self):
        from concurrent.futures import ThreadPoolExecutor
        from ._worker import pipeline
        def search(i):
            if i == 2:
                raise ValueError("rejected")
            return i * 10

        with ThreadPoolExecutor(1) as executor:
            pending = list(pipeline(executor, search, [(i, str(i)) for i in range(4)]))
            self.assertEqual([row for _, row, _ in pending], ["0", "1", "2", "3"])
            for i, _, result in pending:
                if i == 2:
                    with self.assertRaisesRegex(ValueError, "rejected"):
                        result(i)
                else:
                    self.assertEqual(result(i), i * 10)

    def test_rosette_rigid_invariance(self):
        from .rosette import Rosette
        atoms = [6, 6, 7, 8]
        ref = np.array([[0., 0., 0.], [1.4, 0., 0.], [2.5, 1., 0.], [1.4, -1.3, 0.]])
        poses = np.stack([ref, ref[::-1], ref + 2.])
        values = Rosette(ref, atoms).score(poses, atoms)
        self.assertEqual(values[0], 1.)
        self.assertLess(values[1], values[0])
        self.assertLess(values[2], values[0])
        other = Rosette(ref[:, [2, 0, 1]] + 3, atoms)
        np.testing.assert_allclose(other.score(poses[..., [2, 0, 1]] + 3, atoms), values)

    def test_rosette_rejects_unknown_site(self):
        from .__main__ import main
        from contextlib import redirect_stderr
        from io import StringIO

        error = StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            main(["--rosette", "--receptor", "protein.pdb", "--center", "0", "0", "0",
                  "--smiles", "CC", "--out-dir", "unused"])
        self.assertIn("--site", error.getvalue())
