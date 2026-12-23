"""Regression checks for published totals, roster handling and generated tables."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from .model import FLAGS, Leaderboard, ROOT, cluster_interval, research_summaries
from .report import generate


class PublishedEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.board = Leaderboard()

    def test_cpu_pool(self):
        pool = self.board.pooled(self.board.registry["pools"][0])
        self.assertEqual([(row.engine, row.valid) for row in pool], [
            ("Trim 0.14", 846), ("GNINA default", 793), ("Trim 0.13", 772),
            ("GNINA fast", 735), ("smina", 500), ("AutoDock Vina", 479), ("QuickVina 2", 476),
        ])
        self.assertTrue(all(row.cases == 2094 and row.complete for row in pool))
        self.assertEqual((pool[0].near, pool[0].docking), (865, 3))
        self.assertEqual([self.board.summary(c, "CPU", "Trim 0.14").valid
                          for c in ("astex", "posex", "posebusters", "wierbowski", "tide")],
                         [378, 224, 184, 48, 12])

    def test_posex_gpu_and_aligndock(self):
        rows = self.board.summaries("posex", "GPU")
        self.assertEqual([(row.engine, row.valid) for row in rows], [
            ("Mooring + Lodestar", 209), ("Mooring", 202), ("GNINA", 200), ("Uni-Dock", 133),
            ("Vina-GPU 2.1", 127), ("AutoDock-GPU", 124), ("Uni-Dock 2", 123), ("SurfDock", 119),
        ])
        aligned = self.board.summary("aligndock", "CPU", "Trim 0.14")
        self.assertEqual((aligned.cases, aligned.valid, aligned.near), (369, 273, 292))
        self.assertFalse(self.board.summaries("aligndock", "GPU"))

    def test_groups_and_intervals(self):
        expected = {"astex": 65, "posex": 38, "wierbowski": 27, "tide": 33, "aligndock": 61}
        for cohort, count in expected.items():
            self.assertEqual(len({case.group for case in self.board.cohorts[cohort].cases.values()}), count)
        self.assertIsNone(self.board.summary("posebusters", "CPU", "Trim 0.14").macro)
        self.assertIsNone(self.board.paired_interval("posebusters", "CPU", "Trim 0.14", "GNINA default"))
        diff = self.board.paired_interval("posex", "GPU", "Mooring + Lodestar", "GNINA", replicates=1000)
        self.assertAlmostEqual(diff[0], 900 / 463)
        self.assertLess(diff[1], 0)
        self.assertGreater(diff[2], 0)
        self.assertEqual(diff, self.board.paired_interval("posex", "GPU", "Mooring + Lodestar", "GNINA", replicates=1000))

    def test_research_is_separate(self):
        spec = self.board.registry["research"][0]
        results = research_summaries(self.board, spec)
        summary = results["Three-model ensemble"]
        self.assertEqual(sum(row.valid for row in summary), 931)
        self.assertEqual(sum(row.missing for row in summary), 3)
        self.assertNotIn(("astex", "CPU", "Three-model ensemble"), self.board.outcomes)

    def test_generated_documents(self):
        for name, content in generate(self.board).items():
            self.assertEqual((ROOT / "benchmarks/leaderboard" / name).read_text(), content, name)


class FrozenRosterTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.registry = {
            "version": 1,
            "cohorts": [{"id": "cohort", "title": "Cohort", "protocol": "p", "metric": "m",
                         "geometry_cutoff": "le", "expected_cases": 4, "expected_groups": 2,
                         "roster": {"path": "roster.csv", "case_column": "target", "group_column": "group",
                                    "site": "independent"}}],
            "sources": [{"id": "extension", "path": "outcomes.csv", "format": "cpu", "backend": "CPU",
                         "cohort": "cohort", "engine_column": "engine", "hardware_column": "cpu",
                         "timing": "extension-invocation", "expected": {"cohort": ["Alpha", "Beta"]}}],
            "pools": [{"title": "Pool", "backend": "CPU", "cohorts": ["cohort"], "protocol": "p", "metric": "m"}],
        }
        self.roster = [{"target": str(i), "group": "a" if i < 3 else "b", "status": "included"} for i in range(4)]
        self.rows = [self.row(case="0"), self.row(case="1", rmsd=4),
                     self.row(case="2", status="125", error="preparation_failure", rmsd=None)]
        self.write()

    @staticmethod
    def row(case, engine="Alpha", status="0", error="", rmsd=1.5):
        near = rmsd is not None and rmsd <= 2
        return dict(case=case, engine=engine, status=status, evaluation_error=error, site="independent",
                    rmsd_angstrom="" if rmsd is None else rmsd, within_2A=int(near), valid_top1=int(near),
                    cpu="Test CPU", seconds="" if status == "125" else "2.0",
                    **{flag: "" if rmsd is None else 1 for flag in FLAGS})

    def write(self):
        (self.root / "registry.json").write_text(json.dumps(self.registry))
        for name, rows in (("roster.csv", self.roster), ("outcomes.csv", self.rows)):
            with (self.root / name).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    def load(self):
        return Leaderboard(self.root, Path("registry.json"))

    def test_missing_and_preparation_failure(self):
        board = self.load()
        alpha, beta = board.summaries("cohort", "CPU")
        self.assertEqual((alpha.cases, alpha.valid, alpha.preparation, alpha.missing), (4, 1, 1, 1))
        self.assertAlmostEqual(alpha.macro, 1 / 6)
        self.assertEqual((beta.cases, beta.valid, beta.missing), (4, 0, 4))
        self.assertEqual(board.pooled(self.registry["pools"][0]), [])
        self.assertIsNone(board.paired_interval("cohort", "CPU", "Alpha", "Beta"))

    def test_duplicate_outcome(self):
        self.rows.append(self.rows[0])
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate outcome"):
            self.load()

    def test_outside_roster(self):
        self.rows.append(self.row(case="outside"))
        self.write()
        with self.assertRaisesRegex(ValueError, "not in frozen roster"):
            self.load()

    def test_wrong_joint_flag(self):
        self.rows[0]["valid_top1"] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, "Inconsistent geometric/joint"):
            self.load()

    def test_incompatible_pool(self):
        self.registry["pools"][0]["metric"] = "other"
        self.write()
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.load()

    def test_frozen_count(self):
        self.roster.pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "Frozen roster changed"):
            self.load()

    def test_complete_failure_counts_and_micro_pool(self):
        self.rows.append(self.row(case="3", status="124", error="engine_failure", rmsd=None))
        self.write()
        board = self.load()
        alpha = board.pooled(self.registry["pools"][0])[0]
        self.assertEqual((alpha.valid, alpha.preparation, alpha.docking, alpha.missing), (1, 1, 1, 0))

    def test_bootstrap_identical_arms(self):
        self.assertEqual(cluster_interval({"a": 3, "b": 12}, {"a": 0, "b": 0}, replicates=50), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
