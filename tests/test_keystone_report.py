"""Protect the human-readable tables and the new training-only comparisons."""

from copy import deepcopy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.keystone import explorer
from research.keystone.external import tables
from research.keystone.rivet import recount, switch
from research.keystone.verify import read
from research.tributary.kit import load


class StudyReport(unittest.TestCase):
    def test_release_tables_and_csv(self):
        import csv
        from research.keystone import publication

        data = load(explorer.EVIDENCE / "external.json")
        readme = (publication.HERE.parents[1] / "README.md").read_text()
        self.assertIn(publication.comparison(data), readme)
        self.assertIn(publication.test_table(), readme)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "truss.csv"
            publication.export(data, path)
            with path.open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len({(x["panel"], x["method"]) for x in records}), 49)
            self.assertEqual(sum(int(r["cases"]) for r in records[::7]), 2934)
            self.assertEqual([int(r["valid_2A"]) for r in records[:3]], [226, 191, 200])
            self.assertEqual(
                [r["cpu"].split()[-1] for r in records[:3]], ["9655P", "9754", "9575F"]
            )
            with self.assertRaises(FileExistsError):
                publication.export(data, path)
        data["methods"].reverse()
        with self.assertRaises(ValueError):
            publication.comparison(data)

    def test_three_separate_ledgers(self):
        e = explorer.EVIDENCE
        raw = load(e / "external.json")
        self.assertEqual(
            (e.parent / "external/README.md").read_text(), tables.render(raw)
        )
        self.assertEqual(
            {k: p["hits"][0] for k, p in raw["panels"].items()},
            {
                "posex": 226,
                "astex": 374,
                "astex-reverse": 191,
                "tide": 15,
                "wierbowski": 45,
                "redocking": 231,
                "posebusters": 246,
            },
        )
        self.assertEqual(
            sum(
                row["hits"][0] > max(row["hits"][1:]) for row in raw["panels"].values()
            ),
            6,
        )
        self.assertEqual(sum(row["failures"][0] for row in raw["panels"].values()), 5)
        self.assertTrue(
            all(row["hits"][0] > row["hits"][1] for row in raw["panels"].values())
        )
        for key in ("astex", "astex-reverse", "tide", "wierbowski", "posex"):
            low, high = raw["panels"][key]["delta_interval"][2]
            self.assertTrue(low < 0 < high)
        for key in ("redocking", "posebusters"):
            self.assertGreater(raw["panels"][key]["delta_interval"][2][0], 0)

    def test_filters_have_all_inputs_and_escaped_records(self):
        d = explorer.data()
        self.assertEqual(
            (len(d["ledger"]), len(d["sources"]), len(d["followup"])), (840, 128, 2)
        )
        self.assertEqual(d["switch"]["cross"]["lost"]["nine"], 123)
        self.assertEqual(d["pairs"]["cross"]["orientation"]["all"]["cases"], 410)
        tags = {x["study"] for x in d["followup"]}
        self.assertEqual(tags, {"rivet", "dewpoint"})
        d["title"] = "</script><script>test & data</script>"
        page = explorer.render(d)
        self.assertNotIn(d["title"], page)
        payload = re.search(
            r'<script[^>]*id="evidence"[^>]*>(.*?)</script>', page, re.S
        )
        self.assertIsNotNone(payload)
        self.assertEqual(json.loads(payload[1])["title"], d["title"])
        self.assertNotIn("%%STUDY%%", page)
        self.assertIsNone(re.search(r"hw_[a-f0-9]{20}|/Users/|/work/frozen", page))
        self.assertEqual(d["release"][0]["cross"]["valid_2A"], 361)

    def test_annotated_bibliography(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for file in ("references.csv", "READING.md"):
                (root / file).write_bytes((explorer.BASE / file).read_bytes())
            rows = explorer.sources(root)
            self.assertEqual(len({x["url"] for x in rows}), 128)
            self.assertEqual(
                {min(r["year"] for r in rows), max(r["year"] for r in rows)},
                {"1985", "2026"},
            )
            (root / "READING.md").write_text("")
            with self.assertRaises(ValueError):
                explorer.sources(root)

    def test_switch_penalty_cannot_change_the_order_of_challengers(self):
        values = np.array([[0.50], [0.51], [0.59], [0.10], [0.41], [1.0]])
        self.assertEqual(switch.ranks(values, [1.0], -0.2), (0, 2, 2))
        self.assertEqual(switch.ranks(values, [1.0], -0.04), (2, 2, 2))
        self.assertEqual(switch.ranks(values[:1], [1.0], -0.04), (0, 0, 0))
        with self.assertRaises(ValueError):
            switch.ranks(np.array([[np.nan]]), [1.0], 0)

    def test_recompute_groups(self):
        rivet, wet = recount.checked()
        self.assertEqual(
            rivet["tasks"]["cross"]["parts"]["small"]["coverage"]["nine"], 165
        )
        self.assertEqual(
            wet["tasks"]["cross"]["parts"]["all"]["methods"]["occupancy"]["after"], 2107
        )
        e = explorer.EVIDENCE
        broken = deepcopy(rivet)
        n, delta, lo, hi = recount.paired(wet, "cross", "occupancy", "remove")
        self.assertEqual(n, 11)
        self.assertEqual(
            [round(z * 100, 3) for z in (delta, lo, hi)], [0.111, -0.136, 0.362]
        )
        self.assertEqual(recount.paired(wet, "cross", "assign", "occupancy")[0], -11)
        broken["tasks"]["cross"]["counts"][0][4] += 1
        with self.assertRaises(ValueError):
            recount.recount(
                broken,
                read(e, "folds"),
                read(e, "gnomon"),
                load(e / "decision.json"),
                "rivet",
            )


if __name__ == "__main__":
    unittest.main()
