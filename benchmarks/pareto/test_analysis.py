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
    def test_replay_checks_identity_completeness_and_the_unrounded_boundary(self):
        from .replay import compare

        k = ("panel", "case")
        trim = {"q8": {k: Outcome(True, True, .4, "a", "", 2., "1" * 20)},
                "w1": {k: Outcome(True, False, .6, "b", "", 2., "0" + "1" * 19)}}
        anchor = {"q8": {k: 2.}}
        a = dict(panel="panel", case="case", method="q8", pose="a",
                 rmsd_angstrom="2.0000001", aromatic_rmsd_angstrom="2.")
        b = dict(a, method="w1", pose="b", rmsd_angstrom="1.8")
        panels, methods = compare([a, b], trim, {k}, anchor)
        all_rows = panels["panel"]
        self.assertEqual((all_rows.total, all_rows.changed, all_rows.original, all_rows.repeated), (2, 1, 1, 0))
        self.assertEqual((all_rows.paired, all_rows.changed_alt, all_rows.aromatic), (1, 0, 1))
        self.assertEqual(methods["w1"].aromatic, 0)
        for bad in ([a], [a, a], [a, dict(b, pose="wrong")], [b, dict(a, case="other")],
                    [dict(a, aromatic_rmsd_angstrom="nan"), b]):
            with self.assertRaises(ValueError):
                compare(bad, trim, {k}, anchor)

    def test_presets_are_frontier_choices_in_the_shipped_table(self):
        from .compare import NAMES, label
        from .presets import PRESETS, rows_for
        from .study import ROOT
        from .view import tables
        grid = {r["name"]: r for r in tables((ROOT / "comparison.csv").read_text())[label("main")]}
        self.assertEqual([NAMES[k] for k in PRESETS],
                         ["Trim Sprint 1/32", "Trim Scout 1/8", "Trim Cruise 1/4", "Trim Deep full"])
        self.assertTrue(set(PRESETS).issubset(rows_for(grid, best=True)))
        self.assertEqual(int(grid[NAMES["w1"]]["hits"]), int(grid["Trim 0.15"]["hits"]))
        self.assertLess(grid[NAMES["w1"]]["mean"], grid["Trim 0.15"]["mean"])

    def test_pareto_ties(self):
        points = dict(quick=(1., 2), equal=(1., 2), slower=(1.5, 2), best=(2., 4),
                      less=(2., 3), worst=(4., 1), fastest=(.2, 1))
        self.assertEqual(frontier(points), {"quick", "equal", "best", "fastest"})

    def test_signed_interval_ends_and_count_formatting(self):
        from .report import signed_points, table
        self.assertEqual([signed_points(x) for x in (-.031, 0., 1.32)], ["-0.031", "0.0", "+1.3"])
        self.assertIn("| a | 1,025 |", table(["Name", "Count"], [["a", 1025]]))

    def test_nearest_rank_tail_matches_the_independent_timing_protocol(self):
        from .analysis import describe
        cut = [Outcome(False, False, i, "", "") for i in range(20, 0, -1)]
        self.assertEqual(describe(cut)["p95"], 19)
        self.assertEqual(describe(cut[:16])["p95"], 20)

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

    def test_completed_timing_drops_errors_for_all_methods(self):
        from .compare import completed_calls
        def predicted(t, err=""):
            return Outcome(False, False, t, "miss" if not err else "", err)
        results = {
            "Trim Cruise 1/4": {i: predicted(t) for i, t in enumerate([1., 2., 100., 9.])},
            "GNINA default": {0: predicted(8.), 1: predicted(8.), 2: predicted(300., "timeout"),
                              3: predicted(5.)},
            "AutoDock Vina": {i: predicted(1.) for i in range(4)},
        }
        text = completed_calls(results, [0, 1, 2])
        self.assertIn("same 2 cases", text)
        self.assertIn("Trim Cruise 1/4 | 1.500 | 1.500 | 2.000 | 6.00× | 0.75×", text)
        self.assertIn("No case", completed_calls(results, [2]))

    def test_viewer_requires_all_engines_and_escapes_labels(self):
        import csv
        import io
        from .compare import NAMES
        from .view import CONTROLS, render
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("subset engine cases valid_top1 valid_percent within_2A errors "
                        "common_timed mean_s median_s p95_s frontier".split())
        for name in set(NAMES.values()) | CONTROLS:
            writer.writerow(["All cases", name, 4, 2, "50.0000", 3, 0, 4, 1., 1., 1., 1])
        rows = out.getvalue()
        with_extra = rows + "\n".join(rows.splitlines()[1:]).replace("All cases", "</script>")
        html = render(with_extra)
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("/*DATA*/", html)
        for invalid in (rows + rows.splitlines()[-1], "\n".join(rows.splitlines()[:-1]),
                        rows.replace("50.0000", "80.0000", 1),
                        rows.replace(",1.0,1.0,1.0,1", ",1.0,1.0,1.0,0", 1)):
            with self.assertRaises(ValueError):
                render(invalid)

    def test_readme_checks_both_tables_and_keeps_preset_budgets(self):
        from .compare import NAMES
        from .study import FAMILIES
        from .view import CONTROLS, check_readme, readme_tables

        head = "subset,engine,cases,valid_top1,valid_percent,within_2A,errors,common_timed,mean_s,median_s,p95_s,frontier\n"
        rows = head + "".join(
            f"{subset},{method},20,10,50.0000,13,1,19,1,1,1,1\n"
            for subset in ("All cases", *FAMILIES.values()) for method in set(NAMES.values()) | CONTROLS)
        from .figure import render
        from xml.etree import ElementTree

        # Even identical accuracy and runtime for all settings give a valid chart.
        svg = ElementTree.fromstring(render(rows))
        self.assertEqual(len(svg.findall(".//{*}g[@class='measurement']")), 35)
        self.assertEqual(len(svg.findall(".//{*}polyline")), 1)
        main, families = readme_tables(rows)
        for block in (main, families):
            self.assertEqual(len(block.splitlines()), 12)
            self.assertIn("Trim Scout 1/8", block)
            self.assertNotIn("Trim Scout 1/16", block)
            self.assertIn("Trim Cruise 1/4", block)
            self.assertNotIn("Trim Cruise 1/16", block)
            self.assertIn("GNINA fast", block)
        self.assertIn("Valid top-1 (20)", main)
        self.assertIn("10 (50.0%)", main)
        check_readme(rows, "prose\n" + main + "\n\n" + families)
        for changed in (main, families, main + families.replace("10", "11"), main + main + families):
            with self.assertRaisesRegex(ValueError, "README tables"):
                check_readme(rows, changed)

    def test_profile_budget_and_frontier(self):
        from .compare import NAMES
        from .nine import GRID
        from .presets import PRESETS, rows_for
        # An older engine and a box-only control must not affect a new profile choice.
        candidates = {NAMES[code]: dict(hits=1, mean=7.2) for code in GRID}
        for code, hits, mean in [("w1", 10, 5.1), ("n8", 9, 2.4), ("q4", 9, 2.8), ("s32", 4, 1.),
                                 ("v015", 13, .2), ("n4-box", 15, .4)]:
            candidates[NAMES[code]] = dict(hits=hits, mean=mean)
        self.assertEqual(rows_for(candidates, presets=True), list(PRESETS))
        self.assertEqual(rows_for(candidates, limit=5.1), ["w1"])
        self.assertEqual(rows_for(candidates, limit=3.), ["n8"])
        self.assertEqual(rows_for(candidates, limit=1.), ["s32"])
        self.assertEqual(rows_for(candidates, best=True), ["s32", "n8", "w1"])
        for cap in (0., -1., .8, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rows_for(candidates, limit=cap)

    def test_profile_selector_matches_the_requested_subset_only(self):
        from .compare import NAMES, label
        from .presets import summary
        from .view import CONTROLS, snapshot

        # Give a different winner to each subset and remove one launch in both.
        text = "subset,engine,cases,valid_top1,valid_percent,within_2A,errors,common_timed,mean_s,median_s,p95_s,frontier\n"
        for subset, top in (("main", "w1"), ("apo", "q16")):
            for method in sorted(set(NAMES.values()) | CONTROLS):
                best = int(method == NAMES[top])
                k = 2 + best
                text += f"{label(subset)},{method},4,{k},{25*k:.4f},3,1,3,1,1,1,{best}\n"
        self.assertIn("--profile deep --search-budget full", summary(text, limit=2))
        selected = summary(text, limit=2, panel="apo")
        self.assertIn("--profile scout --search-budget sixteenth", selected)
        self.assertIn("Astex apo", selected)
        self.assertIn("4 cases, 3 common timed calls", selected)
        self.assertIn("Fewer than 100", selected)
        self.assertNotIn("deep", summary(text, best=True, panel="apo"))
        self.assertIn("Astex apo · Nine requested poses", snapshot(text, "apo"))
        self.assertIn("**Trim Scout 1/16**", snapshot(text, "apo"))

    def test_aromatic_check_requires_the_same_case_pose_and_reference_distance(self):
        from .symmetry import read_distances

        key = ("panel", "id")
        data = {"q16": {key: Outcome(True, True, .4, "abc", "", 1.99, "1" * 20)}}
        head = "panel,case,method,pose,rmsd_angstrom,aromatic_rmsd_angstrom\n"
        line = "panel,id,q16,abc,1.99,2.01\n"
        with TemporaryDirectory() as temp:
            p = Path(temp) / "scores.csv"
            def check(body):
                p.write_text(head + body)
                return read_distances(p, data, {key: True}, ["q16"])
            self.assertEqual(check(line)["q16"][key], 2.01)
            for bad in ("", line + line, line.replace("abc", "new"), line.replace("id", "ID"),
                        line.replace("q16", "w1"), line.replace("1.99", "2.01"), line.replace("2.01", "nan")):
                with self.subTest(row=bad), self.assertRaises(ValueError):
                    check(bad)

    def test_aromatic_flips_use_the_original_physical_checks_and_all_cases(self):
        from .compare import symmetry_table

        base = {"one": {0: Outcome(False, False, .5, "x", "", 2.1, "1"*20),
                        1: Outcome(False, False, .4, "y", "", 2.1, "1"*19 + "0"),
                        2: Outcome(False, False, None, "", "preparation_failure"),
                        3: Outcome(True, True, 1., "z", "", 1.9, "1"*20)}}
        alt = {"one": {0: 2., 1: 1.9, 2: None, 3: 2.1}}
        self.assertIn("one | 3 | 3 | 1 (25.0%) | 1 (25.0%) | 1 | 1", symmetry_table(base, alt))
        for key, value in [(1, None), (2, 1.)]:
            with self.assertRaises(ValueError):
                symmetry_table(base, {"one": {**alt["one"], key: value}})

    def test_case_audit_preserves_failures_and_rmsd_boundary(self):
        from types import SimpleNamespace
        from .case import show

        key, alt = ("astex", "id"), ("astex-sites", "id")
        study = SimpleNamespace(cases={key: ("occupied", "group"), alt: ("occupied", "group")},
                                lanes={key: 1, alt: 3}, retained={key}, meta={"flags": list("abcdefghijklmnopqrst")})
        study.trim = {"w1": {key: Outcome(False, False, .1, "hash", "", 2.00001, "1"*20),
                             alt: Outcome(True, True, .2, "hash", "", 2., "1"*20)},
                      "q16": {key: Outcome(True, False, .3, "hash", "", 2., "0-" + "1"*18),
                              alt: Outcome(False, False, 300., "", "engine_failure", None, "-"*20)}}
        study.comparators = lambda path: {
            "other": {key: Outcome(False, False, None, "", "preparation_failure", None, "-"*20)}}
        normal = show(study, "id", baselines=Path("."))
        self.assertIn("2.00001 | 20/20 | no | above 2 Å", normal)
        self.assertIn("2.000 | 18/20 | no | a, 1 check missing", normal)
        self.assertIn("other | no launch | unavailable | 0/20 | no | preparation failure", normal)
        second = show(study, "id", alternate=True)
        self.assertIn("outside the pooled counts", second)
        self.assertIn("2.000 | 20/20 | yes | pass", second)
        self.assertIn("300.000 | unavailable | 0/20 | no | engine failure", second)
        with self.assertRaisesRegex(ValueError, "one match"):
            show(study, "unknown")

    def test_package_score_split_requires_whole_rosters(self):
        from .nine import METHODS
        from .nine import CHECK_SETTINGS
        from .nine_audit import panel_scores

        with TemporaryDirectory() as d:
            path = Path(d) / "scores.csv"
            labels = (*METHODS, *("reference-" + key for key in CHECK_SETTINGS))
            data = ["case,engine", *(case + "," + k for case in ("a", "b") for k in labels)]
            path.write_text("\n".join(data) + "\n")
            a, b = (panel_scores(path, paired=True, packaged=flag) for flag in (False, True))
            self.assertEqual(len(a), 60)
            self.assertEqual(len(b), 8)
            self.assertEqual(b["b", "w1"]["engine"], "reference-w1")
            self.assertEqual(a["b", "w1"]["engine"], "w1")
            for corrupt in (data[:-1], data + [data[1]], [*data[:-1], "c,reference-w1"]):
                path.write_text("\n".join(corrupt) + "\n")
                with self.assertRaises(ValueError):
                    panel_scores(path, paired=True, packaged=True)

    def test_validate_linux_build_and_clock(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from .nine import CHECK_SETTINGS
        from .nine_audit import LINUX_BINARIES, verify_linux

        result = Outcome(True, True, 1., "pose", "", 1.2, "1" * 20)
        metadata = dict(versions={}, inputs={}, flags=[], measurements=dict(
            started="2026-01-01T01:00:00+00:00", finished="2026-01-01T01:10:00+00:00",
            cpu="machine", treatments=["example"]))
        metadata["models"] = {k+s: dict(models={"version": 1}, versions={}, **LINUX_BINARIES)
                              for k in CHECK_SETTINGS for s in ("-bounds", "-site")}
        a = SimpleNamespace(cases=["q"], retained={"q"}, lanes={"q": 7}, meta=metadata,
                            trim={k: {"q": result} for k in CHECK_SETTINGS})
        b = deepcopy(a)
        b.agreement = {k: {"q": (result.pose, 0.)} for k in CHECK_SETTINGS}
        b.meta["measurements"].update(started="2026-01-01T01:10:01+00:00",
                                     finished="2026-01-01T01:17:00+00:00", treatments=list(CHECK_SETTINGS))
        verify_linux(a, b)
        for change in ("time", "model", "binary", "assignment", "evaluation", "displacement", "missing", "identity"):
            c = deepcopy(b)
            if change == "displacement":
                c.agreement["w1"]["q"] = ("pose", 0.01)
            elif change == "missing":
                c.agreement["n4"]["q"] = ("pose", None)
            elif change == "identity":
                c.agreement["s32"]["q"] = ("swapped", 0.)
            elif change == "time":
                c.meta["measurements"]["started"] = "2026-01-01T01:00:01+00:00"
            elif change == "model":
                c.meta["models"]["w1-site"]["models"] = {}
            elif change == "binary":
                c.meta["models"]["s32-site"]["archive_binary_sha256"] = "other"
            elif change == "assignment":
                c.lanes["q"] = 9
            else:
                c.trim["q16"]["q"] = Outcome(False, False, 1., "pose", "", 5., "1" * 20)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_linux(a, c)

    def test_complete_profile_grid_plus_controls(self):
        from .nine import GRID, METHODS
        from .run import recipe
        from .study import COLD
        self.assertEqual(len(METHODS), 30)
        self.assertTrue(set(COLD) <= set(METHODS))
        self.assertEqual(sum(k.endswith("-box") for k in METHODS), 5)
        profiles = ("sprint", "scout", "cruise", "deep")
        settings = ("thirtysecond", "sixteenth", "eighth", "quarter", "half", "full")
        self.assertEqual({recipe(k) for k in GRID},
                         {(p, b, False) for p in profiles for b in settings})

    def test_pooled_views_keep_alternative_boxes_out_of_the_count(self):
        from types import SimpleNamespace
        from .compare import grouped
        regular = [("astex", "a"), ("astex", "b"), ("posebusters", "s")]
        extra = [("astex-reverse", "r"), ("redocking", "t")]
        full = regular + extra + [("astex-sites", "b")]
        nine = SimpleNamespace(cases=full, retained=set(regular[1:] + extra))
        cases = {k: Case(k[0], "apo" if k[0] == "astex" else "crystal-centered", k[1]) for k in regular}
        slices = grouped(SimpleNamespace(cases=cases), nine)
        self.assertEqual(slices["all"], regular + extra)
        self.assertEqual(slices["all-unique"], regular[1:] + extra)
        self.assertEqual(slices["unique"], regular[1:])
        self.assertEqual(slices["all-redocking"], [regular[2], extra[1]])
        self.assertEqual(slices["all-cross"], regular[:2] + extra[:1])

    def test_weft_eligibility_uses_the_input_and_keeps_timeouts(self):
        from types import SimpleNamespace
        from .analysis import flexibility
        cases = {0: Case("astex", "occupied", "x"), 1: Case("posex", "independent", "y"),
                 2: Case("astex", "apo", "z")}
        warm = {code: {0: {"rotors": "4", "conditioning_fallback": "1"}, 1: {"rotors": "0"}}
                for code in ("w1", "w4")}
        cold = {code: {0: {"rotors": ""}, 1: {"rotors": "0"}} for code in ("w1", "w4")}
        study = SimpleNamespace(cases=cases, cold_calls=cold, warm_calls=warm)
        self.assertEqual(flexibility(study), {"flexible": [0], "less-flexible": [1]})
        cold["w4"][0]["rotors"] = "3"
        with self.assertRaises(ValueError):
            flexibility(study)

    def test_frontier_resamples_same_groups_for_cost_and_hits(self):
        from .analysis import frontier_frequency
        cases = {i: Case("astex", "occupied", str(i // 2)) for i in range(4)}
        def paired(times, flags):
            return {i: Outcome(bool(flags[i]), bool(flags[i]), t, "", "")
                    for i, t in enumerate(times)}
        # The common roster excludes key 3, but its hit still breaks a tie on accuracy.
        x = paired([1., 1., 1., None], [0, 0, 0, 0])
        y = paired([1., 1., 1., 1000.], [0, 0, 0, 1])
        z = paired([2., 2., 2., .01], [0, 0, 0, 0])
        freq = frontier_frequency(cases, dict(a=x, b=y, c=z), [0, 1, 2], repeats=1000)
        self.assertEqual((freq["b"], freq["c"]), (1., 0.))
        self.assertAlmostEqual(freq["a"], .25, delta=.05)
        # Both thresholds and relative clocks change if we resample the second group.
        a = paired([1., 1., 3., 3.], [1]*4)
        b = paired([2., 2., 2., 2.], [1]*4)
        freq = frontier_frequency(cases, dict(a=a, b=b), list(cases), repeats=1000)
        self.assertAlmostEqual(freq["a"], .75, delta=.05)
        self.assertAlmostEqual(freq["b"], .75, delta=.05)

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
    def test_lane_digest_uses_reconstructed_assignment(self):
        from hashlib import sha256
        from .nine_audit import lane_digest

        rows = {("b", "x"): 10, ("a", "1,2"): 59}
        src = b'panel,case,logical_cpu\na,"1,2",59\nb,x,10\n'
        self.assertEqual(lane_digest(rows), sha256(src).hexdigest())
        rows["a", "1,2"] = 10
        self.assertNotEqual(lane_digest(rows), sha256(src).hexdigest())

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
