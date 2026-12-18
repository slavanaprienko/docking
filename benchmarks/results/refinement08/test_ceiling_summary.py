"""Synthetic tests for the public ceiling export validator."""

import csv
import gzip
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import ceiling_summary as checker
else:
    import ceiling_summary as checker


def _write(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rows():
    base = {
        "case": "cross-1ABC_AA1", "group": "UniProt:Q12345|UniProt:Q23456",
        "cluster": "cross-1ABC_AA1", "matched": "1", "no_pb115": "1", "pool_status": "ok",
        "pool_candidates": "10", "near_native_candidates": "2", "checked_near_native": "2",
        "fresh_physical_checks": "1", "geometry_rescanned": "1", "audit_failures": "0",
        "unavailable_checks": "0", "uff120_unavailable": "1",
        "joint26_status": "hit", "joint26_witness_id": "5", "joint26_witness_rmsd_A": "1.75",
        "joint26_witness_source": "fresh", "joint26_witness_pb26_passes": "26",
        "joint120_status": "miss", "joint120_witness_id": "", "joint120_witness_rmsd_A": "",
        "joint120_witness_source": "", "joint120_witness_pb26_passes": "", "joint120_witness_uff": "",
    }
    for arm in checker.CONTROLS:
        base[f"{arm}_status"] = "ok"
        for metric in checker.CONTROL_METRICS:
            base[f"{arm}_{metric}"] = "0"
    missing = {**base, "case": "cross-2ABC_BB2", "no_pb115": "0", "matched": "0",
               "pool_status": "shared_preparation_failed", "geometry_rescanned": "0"}
    for count in checker.COUNTS:
        missing[count] = "0"
    for endpoint in checker.ENDPOINTS:
        missing[f"{endpoint}_status"] = "unavailable_pool"
        for field in checker.WITNESS[1:]:
            missing[f"{endpoint}_{field}"] = ""
    for arm in checker.CONTROLS:
        missing[f"{arm}_status"] = "shared_preparation_failed"
    return base, missing


class CeilingSummaryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="check-", dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def load(self, rows):
        filename = self.folder / "ceiling.csv.gz"
        _write(filename, checker.FIELDS, rows)
        return checker.read_cases(filename)

    def test_separate_endpoints_and_denominators(self):
        report = checker.summarize(self.load(_rows()))["subsets"]
        all_cases = report["all"]
        self.assertEqual(all_cases["cases"], 2)
        self.assertEqual(all_cases["available_pools"], 1)
        self.assertEqual(all_cases["endpoints"]["joint26"]["fraction_of_intended"], .5)
        self.assertEqual(all_cases["endpoints"]["joint26"]["fraction_of_available_pools"], 1.)
        self.assertEqual(all_cases["endpoints"]["joint120"]["fraction_of_intended"], 0.)
        self.assertEqual(all_cases["endpoints"]["joint26"]["additional_vs_ranker_top9"], 1)
        self.assertEqual(all_cases["endpoints"]["joint26"]["statuses"]["unavailable_pool"], 1)
        self.assertEqual(report["matched"]["cases"], 1)
        self.assertEqual(report["no_pb115"]["cases"], 1)
        self.assertEqual(report["matched_no_pb115"]["cases"], 1)

    def test_reject_bad_witnesses_and_negative_proofs(self):
        hit, missing = _rows()
        for changes in (
            {"joint26_witness_rmsd_A": "nan"}, {"joint26_witness_rmsd_A": "2.0"},
            {"joint26_witness_pb26_passes": "25"}, {"joint26_witness_id": "10"},
            {"joint26_witness_source": "vina"}, {"checked_near_native": "1"},
            {"audit_failures": "1"}, {"geometry_rescanned": "0"},
            {"joint120_witness_uff": "pass"}, {"matched": "0"},
            {"pool_ranker_joint120_top9": "1", "pool_ranker_joint26_top9": "1",
             "pool_ranker_geom_top9": "1"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.load(({**hit, **changes}, missing))
        with self.assertRaises(ValueError):
            self.load((hit, hit))

    def test_indeterminate_case_explicit(self):
        hit, missing = _rows()
        hit["audit_failures"] = "1"
        hit["joint120_status"] = "indeterminate_audit_failure"
        report = checker.summarize(self.load((hit, missing)))["subsets"]["all"]
        self.assertEqual(report["endpoints"]["joint120"]["statuses"]["indeterminate_audit_failure"], 1)

    def test_cross_checks_external_roster_and_controls(self):
        source = _rows()
        records = self.load(source)
        roster = [
            {"case": x["case"], "panel": "cross", "group": x["group"], "cluster": x["cluster"],
             "no_pb115": x["no_pb115"], "shared": x["pool_status"],
             "raw_candidates": x["pool_candidates"], "raw_geom": "1" if x["near_native_candidates"] != "0" else "0"}
            for x in source
        ]
        controls = [
            {"case": x["case"], "panel": "cross", "arm": arm, "status": x[f"{arm}_status"],
             **{metric: x[f"{arm}_{metric}"] for metric in checker.CONTROL_METRICS}}
            for x in source for arm in checker.CONTROLS
        ]
        rp, cp = self.folder / "case.csv", self.folder / "accuracy.csv"
        _write(rp, tuple(roster[0]), roster)
        _write(cp, tuple(controls[0]), controls)
        checker.cross_check(records, rp, cp)
        controls[0]["geom_top9"] = "1"
        _write(cp, tuple(controls[0]), controls)
        with self.assertRaises(ValueError):
            checker.cross_check(records, rp, cp)


if __name__ == "__main__":
    unittest.main()
