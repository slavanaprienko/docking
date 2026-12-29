"""Regression checks for the registered test and historical CPU comparisons."""

from copy import deepcopy
import csv
from io import StringIO
from types import SimpleNamespace
import unittest

from research.armillary import receipt, release
from research.armillary.external import stats, tables


def trial(valid, *, near=None, failed=False):
    return SimpleNamespace(
        valid=valid,
        near=valid if near is None else near,
        failure="docking" if failed else None,
        rmsd=0.8 if valid else float("inf"),
    )


def example():
    # One six-case group and two singleton groups. The first engine has more
    # hits, but the second wins under equal group weighting.
    labels = {i: ("a" if i < 6 else str(i)) for i in range(8)}
    other = {i: trial(i >= 6) for i in labels}
    other[0] = trial(False, failed=True)
    other[1] = trial(False, near=True)
    predictions = {m: other.copy() for m in stats.METHODS[1:]}
    predictions["saros"] = {i: trial(i < 6) for i in labels}
    return predictions, labels


class ComparativeResults(unittest.TestCase):
    def test_group_weighting_changes_the_winner(self):
        table = stats.tabulate(*example())
        data = stats.inspect(table, draws=100)
        self.assertEqual(data["hits"][:2], [6, 2])
        self.assertEqual(data["gained"][:2], [0, 6])
        self.assertEqual(data["lost"][:2], [0, 2])
        self.assertEqual(data["failures"][:2], [0, 1])
        self.assertEqual(data["geometry"][:2], [6, 3])
        self.assertEqual(data["delta"][1], 0.5)
        self.assertAlmostEqual(data["delta_macro"][1], -1 / 3, places=6)
        self.assertEqual(data["delta_interval"][0], [0.0, 0.0])
        self.assertEqual(data, stats.inspect(table, draws=100))

    def test_consistent_coverage_and_joint_criterion(self):
        outcomes, groups = example()
        del outcomes["smina"][7]
        with self.assertRaises(ValueError):
            stats.tabulate(outcomes, groups)
        outcomes["smina"][7] = trial(True, near=False)
        with self.assertRaises(ValueError):
            stats.tabulate(outcomes, groups)
        outcomes["smina"][7] = trial(True, failed=True)
        with self.assertRaises(ValueError):
            stats.tabulate(outcomes, groups)
        counts = stats.tabulate(*example())
        counts[0][1][1][-1] = 1
        with self.assertRaisesRegex(ValueError, "Impossible"):
            stats.inspect(counts, draws=100)

    def test_compare_control_checks_counts_by_group(self):
        data = stats.inspect(stats.tabulate(*example()), draws=100)
        prior = {k: v[1:] for k, v in data.items() if isinstance(v, list)}
        prior.update(cases=data["cases"], groups=data["groups"])
        prior["counts"] = [[n, deepcopy(rows[1:])] for n, rows in data["counts"]]
        stats.compare_control(data, prior)
        prior["counts"][0][1][0][0] = 0
        with self.assertRaisesRegex(ValueError, "Control"):
            stats.compare_control(data, prior)

    def test_csv_and_grid_retain_all_cases_and_methods(self):
        data = stats.inspect(stats.tabulate(*example()), draws=100)
        data["timing_common"] = [
            {"n": 7, "mean": 3, "median": 2} for _ in stats.METHODS
        ]
        report = dict(
            methods=list(stats.METHODS),
            labels=list(stats.LABELS),
            panels={k: data for k in tables.PANELS},
        )
        records = list(csv.DictReader(StringIO(tables.csv_data(report))))
        self.assertEqual(len(records), 56)
        self.assertEqual(len({(r["panel"], r["engine"]) for r in records}), 56)
        self.assertTrue(all(r["cases"] == "8" and r["timed"] == "7" for r in records))
        self.assertEqual(records[1]["saros_only"], "6")
        self.assertEqual(sum(r["task"] == "redocking" for r in records), 16)
        self.assertIn("**75.0%**", tables.grid(report, "brief"))
        self.assertIn("**66.7%**", tables.grid(report, "macro"))
        # A near tie would be misleading at the default precision.
        data["macro"][0] = data["macro"][1] - 0.0001
        close = tables.grid(report, "macro")
        self.assertIn("**66.667%**", close)
        self.assertIn("| 66.657% |", close)
        report["labels"].reverse()
        with self.assertRaises(ValueError):
            tables.grid(report, "mean")


class ReleaseChecks(unittest.TestCase):
    def test_registered_declaration(self):
        manifest = receipt.load(receipt.FOLDER / "freeze.json")
        spec = release.protocol(manifest)
        self.assertEqual(spec["name"], "Saros")
        self.assertEqual(spec["fit"], "train")
        self.assertFalse(
            any(
                spec[k]
                for k in ("pretrained_weights", "external_structures", "test_tuning")
            )
        )
        self.assertEqual(
            spec["environment_sha256"],
            receipt.sha(receipt.ROOT / release.freeze.ENVIRONMENT),
        )

    def test_rejects_inconsistent_aggregate_reports(self):
        historical = receipt.load(receipt.TRUSS / "release/report.json")
        rows = historical["result"]["tasks"]
        times = historical["timing_seconds"]
        release.cohort(rows, times, times)
        for key, value in (
            ("valid_1A", rows["cross"]["valid_2A"] + 1),
            ("family_macro_95", [0.5, 0.1]),
            ("status", {"scored": 0, "missing": 600}),
            ("cases", 599),
        ):
            revised = deepcopy(rows)
            revised["cross"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                release.cohort(revised, times, times)


class PublishedEvidence(unittest.TestCase):
    def test_reports_and_panel_csv_come_from_the_registered_counts(self):
        report = receipt.load(receipt.FOLDER / "external.json")
        for path, parts in tables.documents(report).items():
            body = path.read_text()
            for part in parts:
                with self.subTest(path=path, header=part.splitlines()[0]):
                    self.assertEqual(body.count(part), 1)
        notes = (tables.ROOT / "docs/release-notes.md").read_text()
        self.assertEqual(notes.count(tables.test_table()), 1)
        self.assertEqual(
            (tables.HERE / "panels.csv").read_bytes(),
            tables.csv_data(report).encode("utf8"),
        )

    def test_offline_viewer_uses_the_same_tasks_and_excludes_test_pairs(self):
        from research.armillary.external import viewer

        evidence = viewer.results()
        cross, redock, *panels = evidence["panels"]
        for p, n, groups in [(cross, 600, 33), (redock, 385, 94)]:
            self.assertEqual((p["kind"], p["cases"], p["groups"]), ("test", n, groups))
            self.assertEqual([r["name"] for r in p["rows"]], list(stats.LABELS[:3]))
            for row in p["rows"]:
                self.assertFalse(
                    {"gained", "lost", "delta", "delta_macro"} & row.keys()
                )
                self.assertAlmostEqual(row["hits"] / n, row["rate"], places=6)
        self.assertEqual([p["id"] for p in panels], list(tables.PANELS))
        self.assertEqual(sum(p["cases"] for p in panels), 2934)
        for p in panels:
            self.assertEqual([r["name"] for r in p["rows"]], list(stats.LABELS))
            saros, *controls = p["rows"]
            for row in controls:
                self.assertEqual(
                    saros["hits"] - row["hits"], row["gained"] - row["lost"]
                )
        self.assertNotIn("@@DATA@@", viewer.render(evidence))
        self.assertNotIn("<ligand>", viewer.render({"label": "<ligand>"}))
