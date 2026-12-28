"""Checks on the training-only error audit, including rigid symmetry handling."""

from copy import deepcopy
import unittest

import numpy as np
from rdkit import Chem

from research.keystone import diagnostics, gnomon, verify


class Placement(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(gnomon.classify(True, 2, 0.1, 0.1), "hit")
        self.assertEqual(gnomon.classify(False, 2, 0.1, 0.1), "invalid")
        self.assertEqual(gnomon.classify(False, 2.5, 1.5, 0.1), "shift")
        self.assertEqual(gnomon.classify(False, 2.5, 0.1, 2), "turn")
        self.assertEqual(gnomon.classify(False, 2.5, 0.1, 2.01), "shape")
        self.assertEqual(gnomon.classify(False, None, 2, 2), "unscored")
        for values in [
            (True, 3, 0.1, 1),
            (True, None, 1, 1),
            (False, 2.1, 2.2, 1),
            (False, 2.2, 0.1, np.nan),
        ]:
            with self.assertRaises(ValueError):
                gnomon.classify(*values)

    def test_rigid_symmetry_and_no_reflection(self):
        def mol(smiles):
            m = Chem.MolFromSmiles(smiles)
            m.AddConformer(Chem.Conformer(m.GetNumAtoms()))
            return m

        m = mol("CC(=O)[O-]")
        original = m.GetConformer().GetPositions().copy()
        actual = np.array(
            [[-1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.7, 1.0, 0.0], [0.6, -1.0, 0.0]]
        )
        test = actual[[0, 1, 3, 2]] @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + [
            7.0,
            -1.0,
            3.0,
        ]
        self.assertLess(gnomon.rigid(m, test, actual), 1.0e-5)
        np.testing.assert_array_equal(m.GetConformer().GetPositions(), original)
        chiral = mol("C[C@](F)(Cl)Br")
        source = np.array(
            [[1, 1, 1], [0, 0, 0], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.0]]
        )
        mirror = source * [1, -1, 1]
        self.assertGreater(gnomon.rigid(chiral, source, mirror), 1.0)

    def test_group_reconciliation(self):
        doc = diagnostics.verified()
        for task, (n, _, _) in verify.TASKS.items():
            tally = doc["tasks"][task]
            self.assertEqual(tally["all"]["totals"]["n"], n)
            self.assertEqual(tally["small_miss"]["totals"]["shape"], 0)
        cross = doc["tasks"]["cross"]
        self.assertEqual(cross["losses"]["totals"]["n"], 137)
        self.assertEqual(diagnostics.placement(cross["losses"])[0], round(108 / 137, 6))
        self.assertEqual(diagnostics.placement(cross["miss"])[1], 0.622318)
        self.assertAlmostEqual(
            sum(diagnostics.within_group(doc, "positive", "excess_burial")) / 5,
            0.026,
            places=3,
        )
        with self.assertRaises(ValueError):
            diagnostics.within_group(doc, "small", "direction_down")

    def test_bad_group_size_or_bucket(self):
        d = diagnostics.verified()
        part = d["tasks"]["cross"]["small_miss"]
        for j in [0, 3, 4, 5, 7, 8]:
            bad = deepcopy(part)
            bad["counts"][0][j] += 1
            with self.assertRaises(ValueError):
                diagnostics.verify_stratum(bad, d["columns"])
        f = verify.read(verify.HERE, "folds")
        r = next(
            r for r in f["results"] if r["method"] == "truss" and r["metric"] == "joint"
        )
        with self.assertRaises(ValueError):
            diagnostics.verify_task(
                d["tasks"]["cross"],
                d["columns"],
                f["groups"]["cross"][:-1],
                r["cross"]["paired"][:-1],
            )


if __name__ == "__main__":
    unittest.main()
