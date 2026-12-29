"""Check the limits of the score claims independently of any case files."""

from copy import deepcopy
import io
from contextlib import redirect_stdout
import unittest

import numpy as np

from research.tributary.kit import load
from research.keystone import verify
from research.keystone.validation import freeze


class Evidence(unittest.TestCase):
    def test_recount(self):
        output = io.StringIO()
        with redirect_stdout(output):
            verify.run()
        self.assertIn("297 joint", output.getvalue())
        self.assertIn("999 fitted", output.getvalue())

    def test_invalid_count(self):
        d = verify.read(verify.HERE, "folds")
        candidate = d["results"][0]
        candidate["cross"]["paired"][0][2] = d["groups"]["cross"][0][1]
        with self.assertRaises(ValueError):
            verify.assess([candidate], d["groups"]["cross"], "cross")

    def test_exact_baseline(self):
        from research.keystone.impact import contrasts

        a = np.array([True, False, False, False, False])
        b = np.array([False, True, True, False, False])
        r = contrasts(a, b, np.array([0, 1, 1, 1, 1]))
        self.assertEqual((r["gains"], r["losses"]), (2, 1))
        self.assertEqual(r["difference"], -0.25)
        self.assertEqual(r["min_leave_one"], -1)
        self.assertEqual(r["max_leave_one"], 0.5)

    def test_frozen_qualifications(self):
        proof = [
            load(verify.HERE / (k + ".json"))
            for k in ("training", "decision", "physical", "replay", "source")
        ]
        raw = verify.runtime_files(load(verify.HERE / "freeze.json"), freeze.FILES)
        freeze.check(raw, *proof)
        for n in (freeze.MODEL, "docking/keystone/truss.py"):
            with self.assertRaises(ValueError):
                freeze.check({**raw, n: raw[n] + b" "}, *proof)
        corrupt = deepcopy(proof)
        corrupt[3]["replayed"] = 499
        with self.assertRaises(ValueError):
            freeze.check(raw, *corrupt)
        self.assertEqual(len(set(freeze.FILES)), len(freeze.FILES))
        models = [n for n in freeze.FILES if n.endswith(".json")]
        self.assertEqual(models, [freeze.MODEL])
        self.assertFalse(
            any(x.endswith((".csv", ".zip", ".pdb", ".sdf")) for x in freeze.FILES)
        )

    def test_ring_controls(self):
        a = load(verify.HERE / "circlet.json")
        b = load(verify.HERE / "circlechecks.json")
        self.assertEqual(b["input"], a["input"])
        for task in ("cross", "redock"):
            for item in b["report"][task].values():
                self.assertEqual(item["n"], a["report"][task]["cases"])
                self.assertLessEqual(item["valid"], item["geometry"])
                self.assertEqual(item["unscored"], 0)


if __name__ == "__main__":
    unittest.main()
