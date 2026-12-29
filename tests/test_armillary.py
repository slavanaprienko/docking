"""Synthetic checks for the development-only ensemble study."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.armillary import capsule


class CacheTest(unittest.TestCase):
    def test_coordinates_and_checksums(self):
        try:
            capsule.zstd()
        except (RuntimeError, OSError):
            self.skipTest("libzstd is required for raw search storage")
        rng = np.random.default_rng(3)
        case = dict(
            x=rng.uniform(size=(693, 64)).astype("f"), xyz=rng.normal(size=(64, 12, 3))
        )
        with TemporaryDirectory() as tmp:
            row = capsule.put(Path(tmp), 12, **case)
            copy = capsule.get(tmp, row)
            for k, v in case.items():
                self.assertEqual(copy[k].dtype, v.dtype)
                np.testing.assert_array_equal(copy[k], v)
            with self.assertRaises(ValueError):
                capsule.get(tmp, dict(row, sha256="bad"))
            with self.assertRaises(FileExistsError):
                capsule.put(tmp, 12, **case)

    def test_block_overflow_and_objects(self):
        with self.assertRaises(ValueError):
            capsule.decode(b"\xff" * 6)
        with self.assertRaises(ValueError):
            capsule.encode(x=[object()])
        with self.assertRaises(ValueError):
            capsule.filename(".", -1)


@unittest.skipUnless(
    find_spec("research.armillary._meridian")
    and find_spec("docking.keystone._trellis"),
    "Compile the optional chemistry extensions",
)
class MeridianTest(unittest.TestCase):
    def test_global_motion_atom_permutation(self):
        from research.armillary import _meridian

        rng = np.random.default_rng(18)
        protein = np.zeros((28, 8))
        protein[:, :3] = 4 * rng.normal(size=(28, 3))
        protein[:, 3] = rng.integers(0, 17, size=28)
        ligand = np.zeros((4, 4))
        ligand[:, 3] = [0, 2, 2, 0]
        coords = rng.normal(size=(4, 4, 3))
        maps = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
        a = _meridian.describe(protein, ligand, coords, maps)
        r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        protein[:, :3] = protein[:, :3] @ r + [10, 4, -51]
        b = _meridian.describe(
            protein, ligand, coords[:, ::-1] @ r + [10, 4, -51], maps
        )
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, atol=5.0e-6)
        with self.assertRaises(ValueError):
            _meridian.describe(protein, ligand, coords, [[1, 0, 2, 3]])
        with self.assertRaises(ValueError):
            _meridian.describe(protein, ligand, coords, [[0, 2, 2, 0]])

    def test_an_extra_copy_casts_no_additional_vote(self):
        from research.armillary.compass import support

        rng = np.random.default_rng(133)
        ok = np.zeros((1, 19), bool)
        ok[0, [0, 1, 9, 10, 18]] = True
        common = rng.normal(size=(1, 19, 13))
        pairs = rng.random(size=(1, 19, 19, 5))
        ref = support(ok, common, pairs)
        ok[:, 2] = True
        common[:, 2] = common[:, 1]
        pairs[:, :, 2] = pairs[:, :, 1]
        other = support(ok, common, pairs)
        np.testing.assert_allclose(ref, other)


if __name__ == "__main__":
    unittest.main()
