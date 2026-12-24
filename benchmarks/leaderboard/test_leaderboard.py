"""Regression checks for published totals, roster handling and generated tables."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from .model import (FLAGS, Case, Cohort, Leaderboard, Outcome, ROOT, cluster_interval,
                    expanded_research_board, paired_research_comparison, read_research_outcomes, research_summaries)
from .report import completed_rate, generate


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

    def test_paired_research_progress(self):
        spec = self.board.registry["research"][0]
        rows = paired_research_comparison(self.board, spec, replicates=1000)
        self.assertEqual([(row.cohort, row.gained, row.lost) for row in rows], [
            ("astex", 95, 42), ("posex", 29, 13), ("posebusters", 24, 14),
            ("wierbowski", 10, 9), ("tide", 5, 0),
        ])
        self.assertEqual(sum(row.research_hits - row.reference_hits for row in rows), 85)
        self.assertEqual(sum(row.gained for row in rows), 163)
        self.assertEqual(sum(row.lost for row in rows), 78)
        for row in rows:
            if row.cohort == "posebusters":
                self.assertIsNone(row.groups)
                self.assertIsNone(row.reference_macro)
                self.assertIsNone(row.micro_interval)
                self.assertIsNone(row.macro_interval)
            else:
                self.assertAlmostEqual(row.micro_interval[0], 100 * (row.gained - row.lost) / row.cases)
                self.assertAlmostEqual(row.macro_interval[0], 100 * (row.research_macro - row.reference_macro))
        self.assertEqual(rows, paired_research_comparison(self.board, spec, replicates=1000))

    def test_paired_research_rejects_unexpected_missing_receipt(self):
        spec = self.board.registry["research"][0]
        outcomes = read_research_outcomes(self.board, spec)
        selected = outcomes[(spec["paired_selector"], "posex")]
        selected.pop(next(iter(selected)))
        with self.assertRaisesRegex(ValueError, "Unexpected missing paired research"):
            paired_research_comparison(self.board, spec, outcomes, replicates=100)

    def test_generated_documents(self):
        for name, content in generate(self.board).items():
            self.assertEqual((ROOT / "benchmarks/leaderboard" / name).read_text(), content, name)


class ExpandedEvidenceTest(unittest.TestCase):
    def test_frozen_expanded_denominators(self):
        board = Leaderboard()
        spec = board.registry["expanded_cpu"]
        self.assertEqual(spec["expected_original_cases"], 2094)
        self.assertEqual(spec["expected_added_cases"], 678)
        expected = (162, 301, 178, 37)
        ids = ("posex-extension-human", "posex-extension-nonhuman", "wierbowski-extension", "tide-extension")
        self.assertEqual(tuple(len(board.cohorts[c].cases) for c in ids), expected)
        self.assertNotIn("Trim 0.13", spec["engines"])
        self.assertEqual(len(spec["engines"]), 6)

    def test_completed_expanded_stable_totals(self):
        board = Leaderboard()
        spec = board.registry["expanded_cpu"]
        original = [family["original"] for family in spec["families"]]
        added = [c for family in spec["families"] for c in family["added"]]
        actual = {engine: board.combined_summary(original + added, "CPU", engine) for engine in spec["engines"]}
        self.assertEqual({engine: row.valid for engine, row in actual.items()}, {
            "Trim 0.14": 1185, "GNINA default": 1047, "GNINA fast": 961,
            "smina": 652, "AutoDock Vina": 638, "QuickVina 2": 638,
        })
        self.assertTrue(all(row.complete and row.cases == 2772 for row in actual.values()))

    def test_expanded_research_identity_and_frozen_counts(self):
        board = Leaderboard()
        spec = board.registry["research"][0]
        view = expanded_research_board(board, spec)
        identity = spec["extension"]["identity"]
        original = spec["cohorts"]
        added = ["posex-extension-human", "posex-extension-nonhuman", "wierbowski-extension", "tide-extension"]
        self.assertEqual([view.summary(c, "CPU", identity).valid for c in added], [84, 222, 63, 21])
        self.assertEqual(view.combined_summary(original, "CPU", identity).valid, 931)
        self.assertEqual(view.combined_summary(added, "CPU", identity).valid, 390)
        total = view.combined_summary(original + added, "CPU", identity)
        self.assertEqual((total.valid, total.near, total.cases, total.preparation, total.missing), (1321, 1342, 2772, 1, 0))
        self.assertTrue(all(view.outcomes[("astex", "CPU", identity)][case].failure == "unavailable"
                            for case in spec["unavailable_inputs"]["astex"]))
        self.assertFalse(any(key[2] == identity for key in board.outcomes))
        self.assertEqual(board.combined_summary(original + added, "CPU", "Trim 0.14").valid, 1185)
        expected = {"posex-extension-human": 2.8966119094165386}
        for cohort, mean_seconds in expected.items():
            durations = [value.seconds for value in view.outcomes[(cohort, "CPU", identity)].values() if value.seconds is not None]
            self.assertAlmostEqual(sum(durations) / len(durations), mean_seconds)

    def test_current_release_leaderboard(self):
        board = Leaderboard()
        report = generate(board)["RELEASE.md"]
        self.assertIn("| Trim 0.15 | 931/2,094 (44.5%) | 390/678 (57.5%) | 1,321/2,772 (47.7%) |", report)
        self.assertIn("| Trim 0.15 | 240/463 (51.8%) | 84/162 (51.9%) | 222/301 (73.8%) |", report)

    def test_no_partial_pooling_or_cross_version_merger(self):
        board = Leaderboard()
        ids = ["posex", "posex-extension-human", "posex-extension-nonhuman"]
        good = Outcome(True, True, None, None, None, None, "synthetic")
        fail = Outcome(False, False, "preparation", None, None, None, "synthetic")
        for cohort in ids[1:]:
            board.outcomes[(cohort, "CPU", "Trim 0.14")] = {}
            # Different engine version cannot satisfy a missing original-version outcome.
            board.outcomes[(cohort, "CPU", "Trim 0.15")] = dict.fromkeys(board.cohorts[cohort].cases, good)
        human = board.cohorts[ids[1]].cases
        case = next(iter(human))
        board.outcomes[(ids[1], "CPU", "Trim 0.14")][case] = good
        partial = board.combined_summary(ids, "CPU", "Trim 0.14", common_groups=True)
        self.assertEqual(partial.cases, 926)
        self.assertEqual(partial.missing, 462)
        self.assertEqual(completed_rate(partial), "Pending (462 missing)")
        self.assertIsNone(partial.macro)
        self.assertIsNone(board.combined_paired_interval(ids, "CPU", "Trim 0.14", "GNINA default"))
        for cohort in ids[1:]:
            board.outcomes[(cohort, "CPU", "Trim 0.14")] = dict.fromkeys(board.cohorts[cohort].cases, good)
        board.outcomes[(ids[1], "CPU", "Trim 0.14")][case] = fail
        combined = board.combined_summary(ids, "CPU", "Trim 0.14", common_groups=True)
        self.assertTrue(combined.complete)
        self.assertEqual((combined.valid, combined.preparation, combined.missing), (224 + 462, 1, 0))
        self.assertEqual(completed_rate(combined), "686/926 (74.1%)")
        self.assertIsNotNone(combined.macro)
        bad_spec = dict(board.registry["expanded_cpu"], engines=["Trim 0.15"])
        with self.assertRaisesRegex(ValueError, "unchanged published identity"):
            board.validate_expansion(bad_spec)

    def test_duplicate_case_across_original_and_added_rejected(self):
        board = Leaderboard()
        original = board.cohorts["wierbowski"].cases
        added = board.cohorts["wierbowski-extension"].cases
        added.pop(next(iter(added)))
        duplicate = next(iter(original))
        added[duplicate] = original[duplicate]
        with self.assertRaisesRegex(ValueError, "Duplicate case"):
            board.validate_expansion(board.registry["expanded_cpu"])

    def test_shared_group_macro_and_paired_interval(self):
        board = Leaderboard.__new__(Leaderboard)
        old = {key: Case(key, group, "independent") for key, group in [("a", "shared"), ("b", "other")]}
        added = {key: Case(key, "shared", "independent") for key in ("c", "d", "e")}
        board.cohorts = {name: Cohort({"protocol": "p", "metric": "m"}, cases, True)
                         for name, cases in [("old", old), ("added", added)]}
        good = Outcome(True, True, None, None, None, None, "synthetic")
        miss = Outcome(False, False, None, None, None, None, "synthetic")
        board.outcomes = {("old", "CPU", "A"): {"a": good, "b": miss},
                          ("added", "CPU", "A"): dict.fromkeys(added, good),
                          ("old", "CPU", "B"): dict.fromkeys(old, miss),
                          ("added", "CPU", "B"): dict.fromkeys(added, miss)}
        combined = board.combined_summary(["old", "added"], "CPU", "A", common_groups=True)
        self.assertEqual(combined.macro, .5)
        self.assertEqual((combined.valid, combined.cases), (4, 5))
        estimate, lower, upper = board.combined_paired_interval(["old", "added"], "CPU", "A", "B", replicates=1000)
        self.assertEqual((estimate, lower, upper), (80.0, 0.0, 100.0))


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

    def test_group_macro_bootstrap_equal_weights(self):
        counts = {"small": 1, "large": 9}
        delta = {"small": 1, "large": -9}
        micro = cluster_interval(counts, delta, replicates=1000)
        macro = cluster_interval(counts, delta, replicates=1000, equal_groups=True)
        self.assertEqual(micro[0], -80)
        self.assertEqual(macro[0], 0)
        self.assertEqual(macro[1:], (-100, 100))

    def test_bootstrap_identical_arms(self):
        self.assertEqual(cluster_interval({"a": 3, "b": 12}, {"a": 0, "b": 0}, replicates=50), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
