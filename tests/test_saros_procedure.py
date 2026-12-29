"""Checks on model accounting, validation criteria and matched invocation times."""

import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research.armillary import publication, receipt
from research.armillary.validation import freeze


class Qualification(unittest.TestCase):
    def test_frozen_and_package_environments_match_replay(self):
        root = Path(__file__).resolve().parents[1]
        manifest = root / freeze.ENVIRONMENT
        self.assertIn(freeze.ENVIRONMENT, freeze.FILES)
        self.assertEqual(
            manifest.read_bytes(),
            (root / "research/rapids/train-linux.lock").read_bytes(),
        )
        self.assertIn(
            f"dir={manifest.relative_to(root).parent}",
            (manifest.parent / "setup.sh").read_text(),
        )

        def pinned(path):
            out = []
            for line in path.read_text().splitlines():
                line = line.partition("#")[0].strip()
                if line.startswith("-r "):
                    out.extend(pinned(path.parent / line[3:]))
                elif line:
                    out.append(line.split()[0])
            return sorted(out)

        self.assertEqual(
            pinned(manifest), pinned(root / "docking/saros/requirements.txt")
        )
        self.assertIn("scipy==1.13.1", pinned(manifest))

    def test_paired_timing_table_rejects_inconsistent_ratio(self):
        record = dict(replayed=4719, comparisons=250, smoke=False, threads=1)
        record["timings"] = {
            k: dict(
                n=n,
                truss=dict(mean=3, median=2, p90=5),
                saros=dict(mean=9, median=8, p90=12),
                ratio=3,
                interval=[2, 4],
            )
            for k, n in (("groups", 92), ("random", 160))
        }
        self.assertIn("| Saros | 9.00 s | 8.00 s |", publication.timing(record))
        record["timings"]["groups"]["ratio"] = 1 / 3
        with self.assertRaisesRegex(ValueError, "paired timing"):
            publication.timing(record)

    def test_publication_checks_direction_and_preserves_small_changes(self):
        self.assertEqual(
            publication.change_in_points(1.3, -0.0029, 3.21), "+1.30 [−0.003, +3.21]"
        )
        summary = publication.development(receipt.FOLDER)
        self.assertIn(summary, (receipt.FOLDER.parent / "README.md").read_text())

    def test_strict_gain_and_redocking_floor(self):
        tie = (Fraction(7, 10), Fraction(7, 10))
        up = (Fraction(701, 1000), tie[1])
        edge = (Fraction(68, 100), tie[1])
        below = (Fraction(67999, 100000), tie[1])
        self.assertTrue(receipt.verdict(up, edge)["eligible"])
        self.assertFalse(receipt.verdict(tie, edge)["eligible"])
        self.assertFalse(receipt.verdict(up, below)["eligible"])
        self.assertFalse(
            receipt.verdict((Fraction(55, 100), Fraction(1, 2)), tie)["eligible"]
        )

    def test_anonymous_recount_allows_failures_and_rejected_geometric_hits(self):
        from research.tributary.verify import rates

        def make():
            pooled, macro, ci, gi = rates([(1, 3), (1, 2)])
            diff, change, dci, dgi = rates([(1, 3), (-1, 2)])
            c = dict(
                cases=5,
                groups=2,
                valid_2A=2,
                valid_1A=1,
                valid_2A_rate=pooled,
                family_macro_2A=macro,
                group_bootstrap_95=ci,
                family_macro_95=gi,
                status={"scored": 4, "missing": 1},
            )
            return dict(
                result={"tasks": {"cross": c}},
                diagnostics={
                    "cross": {
                        "geometric_2A": 3,
                        "valid": 2,
                        "rejected_near_native_checks": {"distance": 1, "angle": 1},
                    }
                },
                paired={
                    "cross": dict(
                        cases=5,
                        groups=2,
                        gained=1,
                        lost=1,
                        delta_case_rate=diff,
                        delta_family_macro=change,
                        delta_case_rate_95=dci,
                        delta_family_macro_95=dgi,
                    )
                },
            )

        rows = [[3, 1, 1, 0, 1, 0], [2, 1, 0, 2, 0, 1]]
        old = [[3, 0], [2, 2]]
        record = make()
        with patch.dict(receipt.COHORTS, {"cross": (5, 2)}):
            self.assertEqual(
                receipt.recount("cross", rows, old, record),
                (Fraction(5, 12), Fraction(1, 2)),
            )
            record["diagnostics"]["cross"]["rejected_near_native_checks"] = {}
            with self.assertRaises(ValueError):
                receipt.recount("cross", rows, old, record)

    def test_all_deployed_terms_count(self):
        numbers = {"a": [1, 2, 3.4], "b": {"value": 1.2}}
        self.assertEqual(freeze.fitted(numbers), 4)
        for v in (True, float("inf"), float("nan"), None, "1.1"):
            with self.assertRaises(ValueError):
                freeze.fitted({**numbers, "extra": v})
        self.assertLessEqual(sum(freeze.COUNT.values()), 4096)
        self.assertNotIn("bin/truss", freeze.FILES)
        self.assertIn("bin/saros", freeze.FILES)
        self.assertEqual(
            [f for f in freeze.FILES if f.endswith(".json")], [freeze.MODEL]
        )
        self.assertFalse(any("/evidence/" in f for f in freeze.FILES))

    def test_reproducible_archive(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("a.tar", "b.tar")]
            files = {"bin/saros": b"command", "file": b"data"}
            freeze.pack(paths[0], files)
            freeze.pack(paths[1], dict(reversed(list(files.items()))))
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())


class Timing(unittest.TestCase):
    def test_paired_summary_preserves_shared_cases(self):
        from research.armillary.astrometry import summary

        data = {
            (i, who): scale * (i + 1.0)
            for i in range(4)
            for who, scale in (("truss", 1), ("saros", 3))
        }
        groups = {"random": [0, 2, 3], "groups": [1, 2]}
        trial = summary(data, groups)
        self.assertEqual(trial["random"]["saros"]["median"], 9.0)
        self.assertEqual(trial["groups"]["ratio"], 3.0)
        for key in groups:
            self.assertEqual(trial[key]["interval"], [3.0, 3.0])

    def test_command_results_reject_duplicate_hash_or_time_errors(self):
        from research.armillary.astrometry import validate

        row = dict(index=0, profile="saros", sha256="x", seconds=3.0)
        cfg = dict(cases=[dict(saros="x")])
        jobs = {(0, "saros")}
        self.assertEqual(validate(cfg, [row], jobs), {(0, "saros"): 3.0})
        for data in (
            [row, row],
            [dict(row, sha256="other")],
            [dict(row, seconds=0.0)],
            [dict(row, seconds=float("nan"))],
            [dict(row, profile="truss")],
        ):
            with self.assertRaises(ValueError):
                validate(cfg, data, jobs)
