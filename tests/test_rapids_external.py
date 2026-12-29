"""The external comparisons must retain every case and resample whole groups."""

from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

from research.rapids.external import audit, infer, stats, tables
from research.rapids.verify import EVIDENCE
from research.tributary.kit import load


def outcome(ok):
    return SimpleNamespace(valid=ok, near=ok, failure=None, rmsd=0.9 if ok else 4.0)


def sample():
    groups = {"a": "one", "b": "one", "c": "two", "d": "two", "e": "two"}
    outcomes = {
        m: {k: outcome(k in ("abc" if m == "jade" else "cd")) for k in groups}
        for m in stats.METHODS
    }
    return outcomes, groups


class Aggregates(unittest.TestCase):
    def test_counts_and_intervals(self):
        result = stats.inspect(stats.rows(*sample()), draws=1000)
        self.assertEqual(result["cases"], 5)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["macro"][0], 0.666667)
        self.assertEqual(result["gained"][1], 2)
        self.assertEqual(result["lost"][1], 1)
        self.assertEqual(result["delta"][1], 0.2)
        self.assertEqual(result["delta_macro"][1], 0.333333)
        self.assertEqual(result["within_1"][0], 3)
        self.assertEqual(result["delta_interval"][1], [-0.333333, 1.0])

    def test_impossible_pair(self):
        rows = stats.rows(*sample())
        bad = deepcopy(rows)
        bad[0][1][0][4] = 1
        with self.assertRaisesRegex(ValueError, "Impossible"):
            stats.inspect(bad)
        bad = deepcopy(rows)
        bad[0][1][0][0] = 2.2
        with self.assertRaisesRegex(ValueError, "Invalid"):
            stats.inspect(bad)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            stats.inspect(rows[:1])

    def test_missing_case(self):
        m, g = sample()
        del m["vina"]["a"]
        with self.assertRaisesRegex(ValueError, "roster"):
            stats.rows(m, g)
        m, g = sample()
        g["e"] = None
        with self.assertRaisesRegex(ValueError, "group"):
            stats.rows(m, g)

    def test_only_three_authenticated_inputs(self):
        data = BytesIO()
        originals = [b"protein", b"ligand", b"box"]
        hashes = [hashlib.sha256(s).hexdigest() for s in originals]
        with ZipFile(data, "w") as archive:
            for h, s in zip(hashes, originals):
                archive.writestr(h, s)
            archive.writestr("other", b"mismatch")
        with TemporaryDirectory() as d, ZipFile(data) as packet:
            out = Path(d) / "files"
            infer.inputs(packet, hashes, out)
            self.assertEqual(set(x.name for x in out.iterdir()), set(infer.NAMES))
            self.assertEqual([(out / k).read_bytes() for k in infer.NAMES], originals)
            with self.assertRaisesRegex(ValueError, "three"):
                infer.inputs(packet, hashes + ["other"], Path(d) / "more")
            with self.assertRaisesRegex(ValueError, "Changed"):
                infer.inputs(packet, hashes[:2] + ["other"], Path(d) / "mismatch")

    def test_comparisons_and_tables(self):
        report = load(EVIDENCE / "external.json")
        audit.verify(EVIDENCE)
        guide = (EVIDENCE.parent / "EXTERNAL.md").read_text()
        for table in tables.tables(report).values():
            self.assertIn(table, guide)
        q = report["panels"]["tide"]
        q["gained"][1] += 1
        with self.assertRaisesRegex(ValueError, "tide gained"):
            audit.panel("tide", q)
        q["cases"] -= 1
        with self.assertRaisesRegex(ValueError, "cohort"):
            audit.panel("tide", q)

    def test_offline_report(self):
        from research.rapids.external.explorer import render

        page = render(EVIDENCE)
        self.assertNotIn("@@", page)
        self.assertNotIn("<script src=", page)
        self.assertNotIn("https://", page)
        self.assertIn(load(EVIDENCE / "freeze.json")["archive_sha256"], page)
        self.assertIn("302/600", page)
        self.assertIn("221/366", page)
        self.assertIn("57.3%", page)
        for label in stats.LABELS[1:]:
            self.assertIn(label, page)
        for label, _, _ in audit.PANELS.values():
            self.assertIn(label, page)

    def test_public_tables_and_csv(self):
        import csv
        from research.rapids.publication import comparison, export

        data = load(EVIDENCE / "external.json")
        overview = (EVIDENCE.parents[2] / "research/rapids/RESULTS.md").read_text()
        self.assertIn(comparison(data), overview)
        with TemporaryDirectory() as d:
            target = Path(d) / "results.csv"
            export(data, target)
            with target.open(newline="") as src:
                rows = list(csv.DictReader(src))
            self.assertEqual(len(rows), 42)
            self.assertEqual(len({(r["method"], r["panel"]) for r in rows}), 42)
            self.assertEqual(
                sum(int(r["cases"]) for r in rows if r["method"] == "Jade"), 2934
            )
            for row in rows:
                n = int(row["cases"])
                self.assertAlmostEqual(
                    float(row["case_fraction"]), int(row["valid_2A"]) / n, delta=1e-6
                )
                delta = (int(row["jade_only"]) - int(row["other_only"])) / n
                self.assertAlmostEqual(
                    delta, float(row["jade_minus_method"]), delta=1e-6
                )
