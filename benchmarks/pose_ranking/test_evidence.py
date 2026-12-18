"""Recalculate the public preparation results from the shipped per-case tables."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase, main

import numpy as np

if __package__:
    from .compare import PairedGroups, read_panel
else:
    from compare import PairedGroups, read_panel


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "preparation"


def rows(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


class PreparationEvidence(TestCase):
    def test_case_identity_and_endpoints(self):
        items = json.loads((HERE / "development.json").read_bytes())["items"]
        index = {item["directory"]: (item["component_id"][:12], item["fold"]) for item in items}
        self.assertEqual(len(index), len(items))
        self.assertEqual(len(index), 905)
        panels = {}
        for name in ("redocking", "cross-docking", "ligand-states", "relaxation",
                     "histidines", "snapshots", "ring-states"):
            keys = set()
            for row in rows(name):
                key = row["case"]
                keys.add(key)
                self.assertEqual((row["group"], int(row["fold"])), index[key])
                first, nine = int(row["geometry_first"]), int(row["geometry_top9"])
                self.assertIn((first, nine), ((0, 0), (0, 1), (1, 1)))
                self.assertLessEqual(int(row["first"]), first)
                self.assertLessEqual(int(row["top9"]), nine)
            panels[name] = keys
        self.assertEqual(panels["redocking"], set(index))
        self.assertEqual(panels["cross-docking"], {
            row["case"] for row in rows("redocking") if row["has_history"] == "1"
        })
        self.assertEqual(panels["ligand-states"], set(index) - panels["snapshots"])
        self.assertTrue(panels["snapshots"].isdisjoint(panels["histidines"]))

    def test_ring_states_match_control_budget(self):
        variants = {}
        selected = set()
        arms = {}
        for row in rows("ring-states"):
            key, size = row["case"], int(row["state_count"])
            self.assertEqual(variants.setdefault(key, size), size)
            self.assertIn(size, (2, 3, 4))
            first = int(row["first_state"])
            self.assertIn(first, range(size))
            if row["arm"].startswith("repeats_") or row["arm"] == "parent":
                self.assertEqual(first, 0)
            if row["arm"] == "states_consensus" and first:
                selected.add(key)
            self.assertEqual((row["first"], row["top9"]),
                             (row["declared_first"], row["declared_top9"]))
            arms.setdefault(row["arm"], set()).add(key)
        self.assertEqual(len(variants), 95)
        self.assertEqual(len(selected), 54)
        self.assertEqual(sum(size - 1 for size in variants.values()), 105)
        self.assertEqual(sum(2 * size - 1 for size in variants.values()), 305)
        for panel in arms.values():
            self.assertEqual(panel, set(variants))

    def test_paired_group_intervals(self):
        reference = json.loads((RESULTS / "paired.json").read_bytes())
        for name, panel in reference["panels"].items():
            with self.subTest(panel=name):
                path = RESULTS / f"{name}.csv"
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), panel["sha256"])
                with path.open(encoding="utf-8", newline="") as stream:
                    groups, series = read_panel(stream)
                self.assertEqual(len(groups), panel["cases"])
                self.assertEqual(len(set(groups)), panel["groups"])
                self.assertEqual({k: a.sum(axis=0).tolist() for k, a in series.items()},
                                 panel["totals"])
                grouped = PairedGroups(groups, reference["draws"], reference["seed"])
                for comparison, expected in panel["pairs"].items():
                    arm, baseline = comparison.split(" vs ")
                    for i, endpoint in enumerate(("first", "top9")):
                        stats = grouped.compare(series[arm][:, i], series[baseline][:, i])
                        self.assertEqual(stats.keys(), expected[endpoint].keys())
                        for key, value in stats.items():
                            np.testing.assert_allclose(value, expected[endpoint][key],
                                                       rtol=1e-10, atol=1e-12)

    def test_contact_counts_and_trajectory_rates(self):
        pilot = {row["case"] for row in rows("snapshots")}
        reported = list(rows("timings"))
        self.assertEqual(len(reported), len(pilot))
        self.assertEqual({row["case"] for row in reported}, pilot)
        for row in reported:
            self.assertGreater(int(row["all_atoms"]), int(row["protein_atoms"]))
            self.assertAlmostEqual(8640. / float(row["trajectory_seconds"]),
                                   float(row["ns_per_day"]))
        tracked = {}
        for row in rows("profiles"):
            key = row["comparison"], row["arm"]
            self.assertNotIn(row["case"], tracked.setdefault(key, set()))
            tracked[key].add(row["case"])
            a, b, n = (int(row[field]) for field in ("count_a", "count_b", "common"))
            self.assertTrue(0 <= n <= min(a, b))
            for field, numerator, denominator in (
                    ("f1", 2 * n, a + b), ("precision", n, b), ("recall", n, a)):
                if denominator:
                    self.assertAlmostEqual(float(row[field]), numerator / denominator)
                else:
                    self.assertEqual(row[field], "")
        self.assertIn(("agreement_crystal", "matched"), tracked)
        for cases in tracked.values():
            self.assertEqual(cases, pilot)


if __name__ == "__main__":
    main()
