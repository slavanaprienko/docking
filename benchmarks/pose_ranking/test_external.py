"""Exercise the external audit on invented pose outcomes only."""

from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

if __package__:
    from . import external
else:
    import external


def row(case, group, cluster, arm, scores, status="ok", panel="self"):
    return {"case": case, "panel": panel, "group": group, "cluster": cluster,
            "arm": arm, "status": status,
            **dict(zip(external.OUTCOMES, scores * len(external.METRICS))), "unused": "ignored"}


def csv_text(records, fields=(*external.REQUIRED_FIELDS, "unused")):
    stream = StringIO()
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    stream.seek(0)
    return stream


def fixture():
    rows = []
    for name, group, cluster, candidate, baseline in (
        ("u", "b1", "B", (1, 1), (0, 1)), ("v", "b1", "B", (0, 1), (0, 0)),
        ("w", "b2", "B", (0, 0), (1, 1)), ("x", "a1", "A", (1, 1), (0, 0)),
        ("y", "a1", "A", (0, 0), (0, 1)), ("z", "c1", "C", (1, 1), (0, 0)),
    ):
        rows.extend((row(name, group, cluster, "candidate", candidate, "failed" if name == "w" else "ok"),
                     row(name, group, cluster, "baseline", baseline),
                     row(name, group, cluster, "helper", (0, 0), "timeout" if name == "v" else "ok")))
    return rows


class TestExternal(TestCase):
    def test_registered_exclusions_require_identical_panel_keys(self):
        cases = external.read_panel(csv_text(fixture()), "self")
        records = [dict(case=key, panel="self", group=row.group, cluster=row.cluster,
                        fixture=int(key == "x"), no_pb115=int(key in ("u", "z")))
                   for key, row in cases.items()]
        fields = list(records[0])
        for name, expected in (("no-fixtures", set(cases) - {"x"}), ("no-pb115", {"u", "z"})):
            kept = external.subset_cases(cases, "self", csv_text(records[::-1], fields), name)
            self.assertEqual(set(kept), expected)
        for broken in (records[1:], records + records[:1], [dict(records[0], fixture="yes"), *records[1:]],
                       [dict(records[0], cluster="other"), *records[1:]]):
            with self.assertRaises(ValueError):
                external.subset_cases(cases, "self", csv_text(broken, fields), "no-fixtures")

    def test_bootstrap_and_estimates_match_sorted_cluster_resampling(self):
        cases = external.read_panel(csv_text(fixture()), "self")
        with patch.object(external, "MAX_DRAW_CELLS", 7):
            report = external.summarize(cases, "candidate", "baseline")
        self.assertEqual((report["cases"], report["reference_receptor_groups"], report["dependency_clusters"]),
                         (6, 4, 3))
        self.assertEqual(report["population"], "all_intended")
        self.assertEqual(report["first"]["candidate_successes"], 3)
        self.assertEqual(report["first"]["baseline_successes"], 1)
        self.assertEqual(report["top9"]["candidate_successes"], 4)
        self.assertEqual(report["top9"]["baseline_successes"], 3)
        for name, gains, losses, group_gains in (("first", 3, 1, 3), ("top9", 3, 2, 2)):
            stats = report[name]
            self.assertEqual((stats["gains"], stats["losses"]), (gains, losses))
            self.assertEqual((stats["reference_group_gains"], stats["reference_group_losses"]),
                             (group_gains, 1))

        indices = np.random.default_rng(6206).integers(3, size=(10_000, 3))
        contrasts = (
            ("first", "case_weighted", [1, 0, 1], [2, 3, 1], 50, 100 / 6),
            ("top9", "case_weighted", [0, 0, 1], [2, 3, 1], 400 / 6, 50),
            ("first", "reference_group_weighted", [.5, -.5, 1], [1, 2, 1], 50, 25),
            ("top9", "reference_group_weighted", [0, -.5, 1], [1, 2, 1], 62.5, 50),
        )
        for rank, weighting, nums, dens, candidate, baseline in contrasts:
            with self.subTest(rank=rank, weighting=weighting):
                result = report[rank][weighting]
                expected = 100 * np.array(nums)[indices].sum(axis=1) / np.array(dens)[indices].sum(axis=1)
                np.testing.assert_array_equal(result["ci95_pp"], np.quantile(expected, [.025, .975]))
                self.assertAlmostEqual(result["delta_pp"], 100 * sum(nums) / sum(dens))
                self.assertAlmostEqual(result["candidate_pct"], candidate)
                self.assertAlmostEqual(result["baseline_pct"], baseline)

    def test_common_intersection_includes_the_pair(self):
        cases = external.read_panel(csv_text(fixture()), "self")
        report = external.summarize(cases, "candidate", "baseline", common=["helper"], draws=77, seed=19)
        self.assertEqual(report["population"], "common")
        self.assertEqual(report["common_arms"], ["baseline", "candidate", "helper"])
        self.assertEqual(report["panel_cases"], 6)
        self.assertEqual(report["cases"], 4)
        self.assertEqual(report["first"]["candidate_successes"], 3)
        self.assertEqual(report["first"]["baseline_successes"], 0)
        self.assertEqual(report["top9"]["baseline_successes"], 2)

    def test_one_cluster_and_empty_common(self):
        records = [row("a", "g", "c", "candidate", (1, 1)),
                   row("a", "g", "c", "baseline", (0, 0), "failed")]
        cases = external.read_panel(csv_text(records), "self")
        one = external.summarize(cases, "candidate", "baseline")
        empty = external.summarize(cases, "candidate", "baseline", common=["candidate"])
        self.assertEqual(one["dependency_clusters"], 1)
        self.assertEqual(empty["dependency_clusters"], 0)
        for rank in external.RANKS:
            self.assertEqual(one[rank]["case_weighted"], {
                "candidate_pct": 100., "baseline_pct": 0., "delta_pp": 100., "ci95_pp": None})
            self.assertEqual(empty[rank]["case_weighted"], {
                "candidate_pct": None, "baseline_pct": None, "delta_pp": None, "ci95_pp": None})

    def test_validation(self):
        rows = fixture()
        checks = (
            ([*rows, rows[0]], "repeats panel"),
            (rows[1:], "inconsistent arm roster"),
            ([{**rows[0], "group": "new"}, *rows[1:]], "inconsistent groups or clusters"),
            ([{**r, "cluster": "new"} if r["case"] == "v" else r for r in rows], "multiple dependency clusters"),
            ([{**rows[0], "geom_first": "2"}, *rows[1:]], "binary outcomes"),
            ([{**rows[0], "geom_top9": "0"}, *rows[1:]], "first outcome greater"),
            ([{**rows[0], "status": "failure"}, *rows[1:]], "positive outcome for a failed arm"),
            ([{**rows[1], "status": ""}, *rows[1:]], "nonempty status"),
            ([{**rows[0], "joint26_first": 0, "joint8_first": 0, "joint120_first": 0},
              *rows[1:]], "inconsistent first-pose joint recovery"),
            ([{**rows[0], "joint120_first": "0"}, *rows[1:]], "joint endpoint hierarchy"),
            ([{**rows[0], "joint26_first": "0"}, *rows[1:]], "joint endpoint hierarchy"),
            ([{**rows[0], "valid_first": "0"}, *rows[1:]], "joint endpoint hierarchy"),
            ([{**rows[0], "geom_first": "0"}, *rows[1:]], "joint endpoint hierarchy"),
            ([*rows, {**rows[0], "panel": "cross", "joint8_top9": "2"}], "binary outcomes"),
        )
        for invalid, message in checks:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                external.read_panel(csv_text(invalid), "self")
        for fields in (external.REQUIRED_FIELDS[1:], (*external.REQUIRED_FIELDS, "case")):
            with self.assertRaisesRegex(ValueError, "exactly one column"):
                external.read_panel(csv_text(rows, fields), "self")
        with self.assertRaisesRegex(ValueError, "Unknown or empty panel"):
            external.read_panel(csv_text(rows), "cross")
        cases = external.read_panel(csv_text(rows), "self")
        with self.assertRaisesRegex(ValueError, "Unknown arms"):
            external.summarize(cases, "candidate", "baseline", common=["unknown"])
        with self.assertRaisesRegex(ValueError, "two distinct arms"):
            external.summarize(cases, "candidate", "candidate")
        with self.assertRaisesRegex(ValueError, "positive bootstrap draws"):
            external.summarize(cases, "candidate", "baseline", draws=0)

    def test_cli_uses_panel_and_metric(self):
        records = fixture()
        records.extend((row("u", "other", "different", "candidate", (0, 0), panel="cross"),
                        row("u", "other", "different", "baseline", (1, 1), panel="cross")))
        records[-2].update(geom_first=1, geom_top9=1)
        stdout = StringIO()
        with patch.object(external.Path, "open", return_value=csv_text(records)), redirect_stdout(stdout):
            external.main(["input.csv", "candidate", "baseline", "--panel", "cross", "--metric", "geom",
                           "--seed", "5", "--draws", "7"])
        report = json.loads(stdout.getvalue())
        self.assertEqual((report["panel"], report["metric"], report["seed"], report["draws"]),
                         ("cross", "geom", 5, 7))
        self.assertEqual(report["cases"], 1)
        self.assertEqual(report["first"]["candidate_successes"], 1)
        self.assertEqual(report["first"]["baseline_successes"], 1)


if __name__ == "__main__":
    main()
