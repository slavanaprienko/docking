"""Check public counts and model lineage using synthetic outcomes only."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.tributary import verify
from research.tributary.validation.groups import FIELDS, MODELS, tabulate


class SummaryTests(unittest.TestCase):
    @staticmethod
    def example():
        order = ["101", "000", "111", "111"]
        roster = {
            j: dict(group=j // 2, task="redock" if j == 3 else "cross")
            for j in range(len(order))
        }
        yes = {
            m: {j: int(k[i]) for j, k in enumerate(order)} for i, m in enumerate(MODELS)
        }
        strict = {m: {j: int(j == 2) for j in roster} for m in MODELS}
        return roster, yes, strict

    def test_group_counts_and_identifiers(self):
        rows = list(tabulate(*self.example()))
        self.assertEqual(len(rows), 3)
        data = dict(zip(FIELDS, rows[0]))
        self.assertEqual(data["cases"], 2)
        self.assertEqual(data["101"], 1)
        self.assertEqual(data["000"], 1)
        self.assertEqual(data["flint_1A"], 0)
        self.assertEqual(rows[-1][:2], ["redock", 1])
        with TemporaryDirectory() as folder:
            f = Path(folder) / "counts.csv"

            def write():
                with f.open("w", newline="") as out:
                    csv.writer(out).writerows([FIELDS, *rows])

            write()
            parsed = verify.group_table(f)
            self.assertEqual(len(parsed["cross"]), 2)
            rows[0][2] = 5
            write()
            with self.assertRaisesRegex(ValueError, "paired counts"):
                verify.group_table(f)

    def test_missing_method_and_impossible_nested_outcome(self):
        roster, yes, strict = self.example()
        strict["flint"][0] = 1
        with self.assertRaises(ValueError):
            list(tabulate(roster, yes, strict))
        del yes["canopy"]
        with self.assertRaises(ValueError):
            list(tabulate(roster, yes, strict))

    def test_macro_is_not_case_rate(self):
        micro, macro, a, b = verify.rates([(1, 1), (0, 9)])
        self.assertEqual((micro, macro), (0.1, 0.5))
        self.assertEqual((a, b), ([0.0, 1.0], [0.0, 1.0]))
        self.assertEqual(verify.rates([(-2, 4)]), (-0.5, -0.5, None, None))

    @unittest.skipUnless(
        (verify.EVIDENCE / "validation.json").exists(), "Study summary absent"
    )
    def test_three_issued_commands_and_report(self):
        from research.tributary.tables import tables

        record = verify.load(verify.EVIDENCE / "validation.json")
        verify.evidence(record)
        self.assertIn(
            tables(record), (verify.EVIDENCE.parent / "README.md").read_text()
        )
        comparison = (verify.ROOT / "research/rapids/RESULTS.md").read_text().splitlines()
        original = "\n".join(x for x in comparison if not x.startswith("| Jade | "))
        self.assertIn(tables(record, brief=True), original)
        row = record["methods"]["flint"]
        row["sealed"] = "2100-01-01T00:00:00+00:00"
        with self.assertRaisesRegex(ValueError, "late seal"):
            verify.evidence(record)

    def test_detect_mismatched_fold_counts(self):
        record = verify.load(verify.EVIDENCE / "folds/audit.json")
        verify.training_controls(record)
        record["physical"]["first"]["scores"]["flint"]["cross"]["hits"] += 1
        with self.assertRaises(ValueError):
            verify.training_controls(record)

    @unittest.skipUnless(
        (verify.EVIDENCE / "training.json").exists(), "Training package absent"
    )
    def test_full_training_package(self):
        self.assertEqual(len(verify.models(verify.ROOT, verify.EVIDENCE)), 64)


if __name__ == "__main__":
    unittest.main()
