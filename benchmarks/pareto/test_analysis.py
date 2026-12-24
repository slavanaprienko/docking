"""Keep invalid poses out of joint accuracy and verify the handling of paired cases."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .analysis import difference, frontier, intervals, percentile
from .ledger import read_consensus
from .nine import command, first_pose
from .study import Case, Outcome, outcome


def hits(flags):
    return {k: Outcome(bool(flag), bool(flag), .5, "ok", "") for k, flag in enumerate(flags)}


class StatisticsTests(unittest.TestCase):
    def test_pareto_ties(self):
        points = dict(quick=(1., 2), equal=(1., 2), slower=(1.5, 2), best=(2., 4),
                      less=(2., 3), worst=(4., 1), fastest=(.2, 1))
        self.assertEqual(frontier(points), {"quick", "equal", "best", "fastest"})

    def test_clock_intersection_keeps_misses_in_accuracy(self):
        from .compare import league

        trim = {0: Outcome(True, True, 100., "only", ""),
                1: Outcome(False, False, 2., "also", "")}
        other = {0: Outcome(False, False, None, "", "conversion"),
                 1: Outcome(True, True, 4., "yes", "")}
        values, common, clocks, leaders = league([0, 1], {"w1": trim}, {"engine": other})
        name = "Trim Deep full"
        self.assertEqual(common, [1])
        self.assertEqual(clocks[name]["mean"], 2.)
        self.assertEqual(len(values["engine"]), 2)
        self.assertEqual(sum(row.hit for row in values[name].values()), 1)
        self.assertEqual(leaders, {name})

    def test_nonfinite_scores_and_times(self):
        row = dict(error="", rmsd_angstrom="2.0", checks="1"*20, within_2A="1", valid_top1="1",
                   seconds="0.4", pose="valid")
        self.assertTrue(outcome(row).hit)
        for invalid in ({"rmsd_angstrom": "NaN"}, {"error": "engine_failure"}, {"seconds": "inf"},
                        {"seconds": "0"}, {"checks": "1"*19}, {"checks": "0"+"1"*19},
                        {"rmsd_angstrom": "2.0001"}, {"within_2A": "0"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                outcome(dict(row, **invalid))
        invalid = outcome(dict(row, checks="-"+"1"*19, valid_top1="0"))
        self.assertTrue(invalid.near)
        self.assertFalse(invalid.hit)
        missing = outcome(dict(row, rmsd_angstrom="", within_2A="0", valid_top1="0", checks="-"*20))
        self.assertFalse(missing.near or missing.hit)

    def test_pairing_and_fixed_stratum_weights(self):
        cases = {i: Case("astex" if i < 4 else "posex-extension-human", "occupied", str(i // 2))
                 for i in range(10)}
        a = hits([1]*4 + [0]*6)
        b = hits([0]*4 + [1]*6)
        self.assertEqual(difference(a, b, cases), (4, 6, 6, 4))
        self.assertEqual(intervals(cases, [(a, b), (a, a)], repeats=25), [(20., 20.), (0., 0.)])
        self.assertEqual(percentile([4, 10, 1, 30], .5), 7.)
        self.assertEqual(percentile([30], .95), 30.)

    def test_cluster_members_remain_together(self):
        cases = {i: Case("astex", "occupied", str(i // 2)) for i in range(30)}
        a = hits([0, 1] * 15)
        b = hits([1, 0] * 15)
        self.assertEqual(intervals(cases, [(a, b)], repeats=200), [(0., 0.)])

    def test_aggregate_command_cost_includes_both_decisions(self):
        header = "panel,case,selector,selected,gap_A,seconds_sum\n"
        good = "p,k,tack,n4,1.000000,1.0\np,k,reach,w1,1.500000,1.5\n"
        rows = {name: {("p", "k"): hits([0])[0]} for name in ("n4", "n16", "w1", "q16")}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.csv"
            path.write_text(header + good)
            self.assertEqual(read_consensus(path, rows)["reach"]["p", "k"], ("w1", 1.5))
            for bad in (good.replace(",1.5\n", ",0.5\n"), good.replace("n4", "q16"),
                        good.replace("1.000000", "3.000000")):
                path.write_text(header + bad)
                with self.assertRaises(ValueError):
                    read_consensus(path, rows)


class NineModeTests(unittest.TestCase):
    def test_reads_only_first_even_when_second_is_different(self):
        sdf = "first\n  RDKit\n\natom\nM  END\n$$$$\n"
        count, text = first_pose(sdf + sdf.replace("first", "second"))
        self.assertEqual(count, 2)
        self.assertEqual(text, sdf)
        for invalid in ("", sdf * 10, sdf + "invalid", "$$$$\n" + sdf):
            with self.assertRaises(ValueError):
                first_pose(invalid)

    def test_matched_seed_thread_and_pose_request(self):
        for name in ("s32", "q32", "n8", "w16", "w1", "v015"):
            args = command(Path("src"), Path("ref"), name, Path("out"))
            self.assertEqual(args[args.index("--modes")+1], "9")
            self.assertEqual(args[args.index("--seed")+1], "17")
            self.assertEqual(args[args.index("--threads")+1], "1")
            self.assertEqual("--profile" in args, name != "v015")
