"""Check aligned comparisons and shared cluster draws on invented rows."""

from contextlib import redirect_stdout
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

if __package__:
    from . import aligned
else:
    import aligned


def row(case, group, cluster, arm, endpoint, panel="self"):
    return {"case": case, "panel": panel, "group": group, "cluster": cluster, "arm": arm,
            "geometry": endpoint[0], "joint": endpoint[1], "ignored": "unused"}


def csv_text(records, fields=(*reversed(aligned.FIELDS), "ignored")):
    stream = StringIO()
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    stream.seek(0)
    return stream


def fixture():
    rows = []
    for name, group, cluster, a, b, c in (
        ("a", "g3", "z", (1, 1), (0, 0), (1, 0)), ("b", "g3", "z", (1, 0), (0, 0), (0, 0)),
        ("c", "g4", "z", (0, 0), (1, 1), (1, 1)), ("d", "g1", "a", (1, 0), (1, 1), (0, 0)),
        ("e", "g2", "a", (0, 0), (1, 0), (1, 0)), ("f", "g2", "a", (0, 0), (1, 1), (1, 1)),
        ("g", "g5", "b", (1, 1), (0, 0), (1, 0)),
    ):
        for arm, scores in (("main", a), ("base", b), ("other", c)):
            rows.append(row(name, group, cluster, arm, scores))
    return rows


def reference_ratio(panel, candidate, reference, endpoint, indices, equal_groups):
    delta = panel.outcomes[:, candidate, endpoint] - panel.outcomes[:, reference, endpoint]
    counts, totals = [], []
    groups = np.asarray(panel.groups)
    clusters = np.asarray(panel.clusters)
    for cluster in sorted(set(clusters)):
        member = clusters == cluster
        if equal_groups:
            values = [delta[member & (groups == group)].mean() for group in set(groups[member])]
        else:
            values = delta[member]
        counts.append(len(values))
        totals.append(sum(values))
    sampled = 100 * np.array(totals)[indices].sum(axis=1) / np.array(counts)[indices].sum(axis=1)
    return 100 * sum(totals) / sum(counts), np.quantile(sampled, [.025, .975])


class TestAligned(TestCase):
    def test_counts_rates_and_paired_bootstrap(self):
        panel = aligned.read_panel(csv_text(fixture()), "self")
        with patch.object(aligned, "MAX_DRAW_CELLS", 26):
            report = aligned.summarize(panel, ["base", "other"])
        self.assertEqual((report["cases"], report["reference_receptor_groups"], report["dependency_clusters"]), (7, 5, 3))
        self.assertEqual((report["draws"], report["seed"]), (10_000, 6206))
        self.assertEqual(report["arms"]["main"]["geometry"]["successes"], 4)
        self.assertEqual(report["arms"]["main"]["joint"]["successes"], 2)
        self.assertAlmostEqual(report["arms"]["main"]["geometry"]["case_weighted_pct"], 400 / 7)
        self.assertEqual(report["arms"]["main"]["geometry"]["reference_group_weighted_pct"], 60.)
        self.assertEqual(report["arms"]["main"]["joint"]["reference_group_weighted_pct"], 30.)
        gain_loss = report["paired"]["base"]["main"]["geometry"]
        self.assertEqual((gain_loss["gains"], gain_loss["losses"]), (3, 3))
        self.assertEqual((gain_loss["reference_group_gains"], gain_loss["reference_group_losses"]), (2, 2))

        indices = np.random.default_rng(6206).integers(3, size=(10_000, 3))
        for ref_name, candidates in report["paired"].items():
            self.assertNotIn(ref_name, candidates)
            ref = panel.arms.index(ref_name)
            for name, endpoints in candidates.items():
                arm = panel.arms.index(name)
                for j, endpoint in enumerate(aligned.ENDPOINTS):
                    for w, weighting in enumerate(aligned.WEIGHTINGS):
                        with self.subTest(reference=ref_name, candidate=name, endpoint=endpoint, weighting=weighting):
                            delta, ci = reference_ratio(panel, arm, ref, j, indices, bool(w))
                            actual = endpoints[endpoint][weighting]
                            self.assertAlmostEqual(actual["delta_pp"], delta)
                            np.testing.assert_allclose(actual["ci95_pp"], ci, atol=2.e-13, rtol=0.)

    def test_one_cluster_and_identical_arms(self):
        records = [r for r in fixture() if r["cluster"] == "a"]
        one = aligned.summarize(aligned.read_panel(csv_text(records), "self"), "base")
        self.assertEqual(one["dependency_clusters"], 1)
        for estimate in one["paired"]["base"].values():
            for endpoint in aligned.ENDPOINTS:
                for weighting in aligned.WEIGHTINGS:
                    self.assertIsNone(estimate[endpoint][weighting]["ci95_pp"])

        records = fixture()
        records += [{**r, "arm": "duplicate"} for r in records if r["arm"] == "base"]
        report = aligned.summarize(aligned.read_panel(csv_text(records), "self"), "base", draws=123, seed=0)
        pair = report["paired"]["base"]["duplicate"]
        for endpoint in aligned.ENDPOINTS:
            self.assertEqual(pair[endpoint]["gains"], 0)
            self.assertEqual(pair[endpoint]["losses"], 0)
            for weighting in aligned.WEIGHTINGS:
                self.assertEqual(pair[endpoint][weighting], {"delta_pp": 0., "ci95_pp": [0., 0.]})

    def test_roster_scope_and_reordering(self):
        cross = [row("a", "g3", "independent", "main", (1, 1), panel="cross"),
                 row("a", "g3", "independent", "base", (0, 0), panel="cross")]
        records = fixture() + cross
        panel = aligned.read_panel(csv_text(records), "self")
        shuffled = aligned.read_panel(csv_text(list(reversed(records))), "self")
        self.assertEqual(panel.cases, shuffled.cases)
        self.assertEqual(panel.arms, shuffled.arms)
        np.testing.assert_array_equal(panel.outcomes, shuffled.outcomes)
        self.assertEqual(aligned.summarize(panel, ["base"], draws=201),
                         aligned.summarize(shuffled, ["base"], draws=201))
        self.assertEqual(aligned.read_panel(csv_text(records), "cross").cases, ("a",))

    def test_validation(self):
        records = fixture()
        invalid_tables = [
            (records[:1] + records, "repeats panel"),
            (records[1:], "inconsistent arm roster"),
            ([{**records[0], "group": "g6"}, *records[1:]], "inconsistent groups or clusters"),
            ([{**records[0], "cluster": "separate"}, *records[1:]], "multiple dependency clusters"),
            ([{**records[0], "arm": " main"}, *records[1:]], "nonempty identifiers"),
            ([{**records[0], "joint": "1.0"}, *records[1:]], "requires binary outcomes"),
            ([{**records[0], "geometry": 0}, *records[1:]], "joint no greater"),
            ([*records, {**records[0], "panel": "cross", "joint": ""}], "requires binary outcomes"),
        ]
        for table, message in invalid_tables:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                aligned.read_panel(csv_text(table), "self")
        for fields in (aligned.FIELDS[:-1], (*aligned.FIELDS, "arm")):
            with self.assertRaisesRegex(ValueError, "exactly one column"):
                aligned.read_panel(csv_text(records, fields), "self")
        with self.assertRaisesRegex(ValueError, "Unknown or empty panel"):
            aligned.read_panel(csv_text(records), "cross")
        panel = aligned.read_panel(csv_text(records), "self")
        for bad in ((), ["base", "base"], ["unknown"], None):
            with self.subTest(references=bad), self.assertRaises(ValueError):
                aligned.summarize(panel, bad)
        for kwargs in ({"draws": 0}, {"draws": 2.5}, {"seed": -1}, {"seed": True}):
            with self.assertRaisesRegex(ValueError, "positive integer draws"):
                aligned.summarize(panel, "main", **kwargs)

    def test_cli_repeated_reference_and_json(self):
        stdout = StringIO()
        with patch.object(aligned.Path, "open", return_value=csv_text(fixture())), redirect_stdout(stdout):
            aligned.main(["synthetic.csv", "--panel", "self", "--reference", "base", "--reference", "other"])
        report = json.loads(stdout.getvalue())
        self.assertEqual((report["panel"], report["references"]), ("self", ["base", "other"]))
        self.assertEqual(set(report["paired"]), {"base", "other"})
        self.assertEqual(set(report["paired"]["base"]), {"main", "other"})

    def test_cli_gzip_matches_utf8_csv(self):
        csv_bytes = ("\ufeff" + csv_text(fixture()).getvalue()).encode("utf-8")
        with TemporaryDirectory() as temporary:
            plain = Path(temporary) / "synthetic.csv"
            compressed = plain.with_suffix(".csv.gz")
            plain.write_bytes(csv_bytes)
            compressed.write_bytes(gzip.compress(csv_bytes))
            reports = []
            for path in (plain, compressed):
                stdout = StringIO()
                with redirect_stdout(stdout):
                    aligned.main([str(path), "--panel", "self", "--reference", "base"])
                reports.append(json.loads(stdout.getvalue()))
        self.assertEqual(*reports)


if __name__ == "__main__":
    main()
