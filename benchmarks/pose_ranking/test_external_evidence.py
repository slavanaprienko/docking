"""Reconstruct the external Fixed Dock and Vina comparisons from released data."""

import csv
import json
from pathlib import Path
from unittest import TestCase, main

import numpy as np

if __package__:
    from .external import read_panel, subset_cases, summarize
else:
    from external import read_panel, subset_cases, summarize


RESULTS = Path(__file__).resolve().parents[1] / "results" / "external07"
PRIMARY = ("default", "thorough_fitted", "raw_native")


class ExternalEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = {}
        for panel in ("self", "cross"):
            with (RESULTS / "posex.csv").open(encoding="utf-8", newline="") as stream:
                cls.panels[panel] = read_panel(stream, panel)

    def test_cohorts_and_overlaps(self):
        receipt = json.loads((RESULTS / "posex-receipt.json").read_bytes())
        self.assertEqual(receipt["agreement"]["paired_comparisons"], 96)
        self.assertEqual(receipt["geometry_and_26_check_groups"], {"cross": 638, "self": 222})
        with (RESULTS / "posex-overlap.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 860)
        self.assertEqual(len({row["case"] for row in rows}), len(rows))
        for row in rows:
            self.assertIn(row["case"], self.panels[row["panel"]])
            for key in ("entry", "accession", "sequence", "ccd", "graph"):
                self.assertEqual(row["selector_" + key], "0")
        for panel, cases in self.panels.items():
            self.assertEqual(len(cases), receipt["geometry_and_26_check_groups"][panel])
            self.assertEqual(len(next(iter(cases.values())).arms), 18)
            with (RESULTS / "posex-cases.csv").open(encoding="utf-8", newline="") as stream:
                selected = subset_cases(cases, panel, stream, "no-pb115")
            self.assertEqual(set(selected), {row["case"] for row in rows
                                            if row["panel"] == panel and row["pb_protein"] == "0"})

    def check_recovery(self, panel, expected, *, common=None, subset=None,
                       candidate="pool_ranker", baseline="vina", draws=16):
        cases = self.panels[panel]
        if subset:
            with (RESULTS / "posex-cases.csv").open(encoding="utf-8", newline="") as stream:
                cases = subset_cases(cases, panel, stream, subset)
        report = summarize(cases, candidate, baseline, common=common, draws=draws)
        found = [report["cases"]]
        for name in ("candidate_successes", "baseline_successes"):
            found.extend(report[rank][name] for rank in ("first", "top9"))
        self.assertEqual(tuple(found), expected)
        return report

    def test_intended_and_matched(self):
        self.check_recovery("self", (222, 118, 187, 102, 151))
        self.check_recovery("cross", (638, 227, 405, 159, 263))
        self.check_recovery("self", (204, 111, 178, 102, 151), common=PRIMARY)
        joint = self.check_recovery("cross", (612, 222, 394, 159, 263), common=PRIMARY, draws=10_000)
        self.assertEqual((joint["reference_receptor_groups"], joint["dependency_clusters"]), (41, 40))
        for rank, wins, losses, case, group in [
            ("first", 102, 39, [1.32, 20.64], [-4.71, 17.55]),
            ("top9", 165, 34, [11.55, 32.35], [4.73, 25.77]),
        ]:
            row = joint[rank]
            self.assertEqual((row["gains"], row["losses"]), (wins, losses))
            np.testing.assert_allclose(row["case_weighted"]["ci95_pp"], case, atol=0.005)
            np.testing.assert_allclose(row["reference_group_weighted"]["ci95_pp"], group, atol=0.005)

    def test_disclosures(self):
        for panel, excluded, new in [
            ("self", (202, 110, 177, 102, 151), (105, 54, 91, 54, 79)),
            ("cross", (610, 220, 392, 159, 263), (236, 87, 163, 88, 119)),
        ]:
            self.check_recovery(panel, excluded, common=PRIMARY, subset="no-fixtures")
            self.check_recovery(panel, new, common=PRIMARY, subset="no-pb115")

    def test_extra_experimental_information(self):
        common = ("with_history", "free_history", "guided_history", "free_contacts",
                  "guided_contacts", "guided_switch")
        for panel, expected in [("cross", (624, 288, 441, 227, 405)),
                                ("self", (218, 137, 191, 118, 187))]:
            self.check_recovery(panel, expected, common=common, candidate="prior_contacts",
                                baseline="pool_ranker")
        self.check_recovery("cross", (638, 283, 435, 285, 434),
                            candidate="water_all_sites", baseline="guided_contacts")
        self.check_recovery("cross", (638, 283, 436, 278, 431),
                            candidate="water_matched", baseline="water_null")


if __name__ == "__main__":
    main()
