"""Synthetic arithmetic and checksum regression tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import verify


class PotencyExportTests(unittest.TestCase):
    def test_exact_weighted_percentiles(self):
        draws = {(5, 0, 0, 0, 0): 25, (0, 0, 0, 0, 5): 75}
        self.assertEqual(verify.interval([-1., -.5, 0., .5, 1.], draws), [-1., 1.])
        # Four ordered values -1, 1, 1, 1 give a linearly interpolated lower bound.
        self.assertAlmostEqual(verify.interval([-1., -.5, 0., .5, 1.],
                                              {(5, 0, 0, 0, 0): 1, (0, 0, 0, 0, 5): 3})[0], -.85)

    def test_paired_constant_and_leave_one_out(self):
        a = {key: {"spearman": .2} for key in verify.POCKETS}
        b = {key: {"spearman": .2} for key in verify.POCKETS}
        draws = {(1, 1, 1, 1, 1): 100}
        flat = verify.contrast(a, b, {}, draws)
        self.assertEqual(flat["target_ci"], [0., 0.])
        self.assertEqual(flat["sign_flip"], 1.)
        self.assertEqual(flat["common"]["matched_rows"], 0)
        self.assertIsNone(flat["common"]["mean_change"])
        for row in a.values():
            row["spearman"] = .4
        greater = verify.contrast(a, b, {}, draws)
        self.assertTrue(greater["large"])
        self.assertEqual(greater["sign_flip"], .0625)
        self.assertTrue(all(value == .2 for value in greater["leave_one_out"].values()))

    def test_portable_bundle_and_modified_file(self):
        result = verify.verify(verify.HERE)
        self.assertEqual(len(result["summary"]), 31)
        self.assertFalse(result["primary_large"])
        self.assertEqual(result["summary"]["repaired"]["covered"], 28)
        with TemporaryDirectory(dir=verify.HERE) as name:
            root = Path(name)
            for file in ("pocket-metrics.csv", "paired-complete.csv", "target-bootstrap.csv",
                         "summary.json", "provenance.json"):
                (root / file).write_bytes((verify.HERE / file).read_bytes())
            (root / "summary.json").write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify.verify(root)


if __name__ == "__main__":
    unittest.main()
