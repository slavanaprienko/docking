"""Verify the public paired outcomes against the development split and numeric report."""

import csv
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from .compare import PairedGroups, read_panel
else:
    from compare import PairedGroups, read_panel


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "preparation"


class TestPublicPanels(unittest.TestCase):
    def test_reports_are_paired_and_recomputable(self):
        manifest = json.loads((HERE / "development.json").read_bytes())
        cases = {r["directory"]: r for r in manifest["items"]}
        results = json.loads((DATA / "paired.json").read_bytes())
        self.assertEqual(len(cases), 905)
        cohorts = {"redocking": 905, "cross-docking": 455, "ligand-states": 881, "relaxation": 38}
        self.assertTrue(set(cohorts).issubset(results["panels"]))
        for name, count in cohorts.items():
            with self.subTest(panel=name):
                path = DATA / (name + ".csv")
                data = results["panels"][name]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), data["sha256"])
                with path.open(newline="") as stream:
                    groups, table = read_panel(stream)
                self.assertEqual(count, len(groups))
                self.assertEqual(data["cases"], count)
                self.assertEqual(data["groups"], len(set(groups)))
                with path.open(newline="") as stream:
                    for row in csv.DictReader(stream):
                        case = cases[row["case"]]
                        self.assertEqual(row["group"], case["component_id"][:12])
                        self.assertEqual(int(row["fold"]), case["fold"])
                        g = int(row["geometry_first"]), int(row["geometry_top9"])
                        self.assertIn(g, [(0, 0), (0, 1), (1, 1)])
                        self.assertLessEqual(int(row["first"]), g[0])
                        self.assertLessEqual(int(row["top9"]), g[1])
                self.assertEqual(data["totals"], {k: a.sum(axis=0).tolist() for k, a in table.items()})
                sampler = PairedGroups(groups, draws=results["draws"], seed=results["seed"])
                for key, expected in data["pairs"].items():
                    left, right = key.split(" vs ")
                    for i, endpoint in enumerate(["first", "top9"]):
                        calculated = sampler.compare(table[left][:, i], table[right][:, i])
                        self.assertEqual(calculated.keys(), expected[endpoint].keys())
                        for field, value in calculated.items():
                            np.testing.assert_allclose(value, expected[endpoint][field], rtol=0, atol=1.e-10,
                                                       err_msg=f"{name} {key} {endpoint} {field}")


if __name__ == "__main__":
    unittest.main()
