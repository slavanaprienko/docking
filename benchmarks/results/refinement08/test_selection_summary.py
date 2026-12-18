"""Check candidate accounting with synthetic records and the public archive."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_summary as selection


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.row = dict(case="cross-X", kept="250", near="1", status="joint_pass", witness="201",
                        rmsd_A="1.5", pose_sha256="a" * 64, ranker24_near="1", history24_near="1")
        self.pool = dict(case="cross-X", pool_candidates="920", near_native_candidates="2",
                         pool_status="ok", joint26_status="hit", matched="1", no_pb115="0")
        self.choice = dict(case="cross-X", status="ok", joint26_first="0", joint26_top9="1",
                           frozen_common_vina="1", no_pb115="0")

    def test_witness(self):
        self.assertEqual(selection.check(self.row, self.pool, self.choice)["kept_joint"], 1)
        for change in (dict(near="0"), dict(kept="247"), dict(witness="920"), dict(rmsd_A="2"),
                       dict(rmsd_A="nan"), dict(pose_sha256="g" * 64), dict(kept="377")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                selection.check({**self.row, **change}, self.pool, self.choice)

    def test_discarded(self):
        miss = dict(self.row, status="no_physical_pass", witness="", rmsd_A="", pose_sha256="")
        with self.assertRaises(ValueError):
            selection.check(miss, self.pool, self.choice)
        unchanged = dict(self.choice, joint26_top9="0")
        self.assertEqual(selection.check(miss, self.pool, unchanged)["kept_joint"], 0)

    def test_input_failure(self):
        failed = "shared_preparation_failed"
        row = dict(self.row, status=failed, kept="0", near="0", witness="", rmsd_A="", pose_sha256="",
                   ranker24_near="0", history24_near="0")
        pool = dict(self.pool, pool_status=failed, pool_candidates="0", near_native_candidates="0",
                    joint26_status="miss", matched="0")
        choice = dict(self.choice, status=failed, joint26_top9="0", frozen_common_vina="0")
        self.assertEqual(selection.check(row, pool, choice)["cases"], 1)

    def test_archive(self):
        totals = selection.summarize()
        self.assertEqual(totals["all"]["kept"], 159044)
        self.assertEqual(totals["all"]["kept_joint"], 500)
        self.assertEqual(totals["matched"]["atom_first"], 256)
        self.assertEqual(totals["matched_new_receptors"]["kept_joint"], 187)


if __name__ == "__main__":
    unittest.main()
