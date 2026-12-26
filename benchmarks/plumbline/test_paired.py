"""Exercise schedule and integrity checks without an installed control binary."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import tandem
from .paired import ratios, verify_pair


class Reproduction(unittest.TestCase):
    def test_repeats_require_a_fixed_prefix_and_candidate_count(self):
        from .audit import verify_rounds
        from docking.plumbline.archipelago import Plan, protocol, seeds

        study = dict(seed=17, repeats=protocol("three"), basin=dict(limit=128))
        draws = [
            dict(seed=s, candidates=1100, voters=128, support=0.3)
            for s in seeds(study["seed"], Plan())
        ]
        full = dict(candidates=3300, rounds=draws)
        early = dict(candidates=2200, rounds=draws[:2])
        verify_rounds(study, full)
        verify_rounds(dict(study, repeats=protocol("adaptive")), early)
        for change in (
            early,
            dict(full, candidates=3200),
            dict(full, rounds=draws[::-1]),
        ):
            with self.assertRaises(ValueError):
                verify_rounds(study, change)

    def test_supplement_binds_both_files(self):
        from benchmarks.pareto.stage import sha
        from .audit import supplement

        with TemporaryDirectory() as d:
            study = Path(d) / "study.json"
            table = Path(d) / "seabed.csv.gz"
            study.write_text("{}")
            table.write_bytes(b"results")
            (Path(d) / "seabed.sha256").write_text(
                f"{sha(study)}  study.json\n{sha(table)}  seabed.csv.gz\n"
            )
            supplement(table)
            for path in (study, table):
                before = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    supplement(table)
                path.write_bytes(before)

    def test_compare_like_digests_and_count_missing_predictions(self):
        from benchmarks.box.report import Score
        from .paired import agreement

        miss = Score("pose", False, False, False)
        hit = Score("pose", True, True, False)
        failure = Score("", False, False, True)
        old = {1: Score("sdf", True, True, False), 2: hit, 3: miss, 4: failure}
        new = {1: hit, 2: failure, 3: hit, 4: hit}
        hashes = {1: "sdf", 2: "", 3: "pose", 4: "new"}
        report = agreement(old, new, hashes)
        self.assertEqual(report["predictions_in_both"], 2)
        self.assertEqual(report["identical"], 2)
        self.assertEqual(report["different_verdict_same_output"], 1)
        self.assertEqual((report["gained"], report["lost"]), (2, 1))
        self.assertEqual((report["previous"], report["current"]), (2, 3))
        with self.assertRaises(ValueError):
            agreement(old, new, {1: "sdf"})


class Seabed(unittest.TestCase):
    def test_pool_ranks_preserve_order_and_require_the_same_valid_pose(self):
        from .seabed import first_hits, validate

        orders = {
            "minimum": [3, 0, 1, 2],
            "compact": [2, 0, 1, 3],
            "wall": [0, 2, 1, 3],
        }
        checked = []

        def physical(i):
            checked.append(i)
            return ("1" * 19 + "0" if i == 2 else "1" * 20), ""

        ranks, trace = first_hits(
            orders, [False, True, True, True], lambda i: i in (1, 2), physical
        )
        self.assertEqual(ranks, {"minimum": 3, "compact": 1, "wall": 2, "joint": 3})
        self.assertEqual(checked, [2, 1])
        row = dict(n=4, failed=0, trace=json.dumps(trace), **ranks)
        self.assertEqual(validate(row)["checked"], 2)
        for change in ({"minimum": 0}, {"trace": "[]"}, {"joint": 2}, {"wall": 3}):
            with self.assertRaises(ValueError):
                validate(row | change)

    def test_unmodified_pool_is_larger_than_the_checked_shortlist(self):
        from .seabed import first_hits, LIMIT, ORDERS, validate

        n = LIMIT + 1
        ranks, trace = first_hits(
            {k: range(n) for k in ORDERS},
            [True] * n,
            lambda i: i == LIMIT,
            lambda i: self.fail("Below cutoff"),
        )
        result = validate(dict(n=n, failed=0, trace=json.dumps(trace), **ranks))
        self.assertEqual(
            (result["compact"], result["joint"], result["checked"]), (n, 0, 0)
        )

    def test_centroid_filter_uses_every_reference_and_allows_for_output_rounding(self):
        import numpy as np
        from .seabed import possible

        xyz = np.zeros((3, 2, 3))
        xyz[:, :, 0] = [[-1, 1], [2, 2.0001], [5, 8]]
        centers = np.array([[11, 0, 0], [0, 0, 0]])
        self.assertEqual(possible(xyz, centers).tolist(), [True, True, False])


class Landfall(unittest.TestCase):
    def test_chart_counts_use_all_cases_and_shared_clocks(self):
        from types import SimpleNamespace
        from .landfall import GNINA, Record, summarize

        cases = {i: SimpleNamespace(family="a", group=int(i == 2)) for i in range(3)}
        scores = {
            GNINA: {
                0: Record(False, False, False, 10),
                1: Record(True, False, True, 12),
                2: Record(False, False, False, None),
            },
            "X": {
                0: Record(True, True, True, 2),
                1: Record(False, False, True, 4),
                2: Record(True, False, True, 90),
            },
        }
        data = summarize(cases, list(cases), scores, {GNINA: {}, "X": {}})
        self.assertEqual((data["timed"], data["n"], data["groups"]), (2, 3, 2))
        a, b = data["methods"]
        self.assertEqual((a["seconds"], b["seconds"]), (11, 3))
        self.assertEqual((a["groups"], b["groups"]), (25, 75))
        self.assertEqual(b["valid"], [2, 2, 1])
        self.assertEqual(b["precise"], [1, 1, 0])
        self.assertEqual(b["near"], [3, 2, 0])
        self.assertEqual(data["shared"]["valid"], [[1, 0], [0, 2]])
        self.assertEqual(data["shared"]["near"], [[1, 1], [1, 3]])
        self.assertEqual(data["shared"]["precise"], [[0, 0], [0, 1]])
        with self.assertRaises(ValueError):
            Record(False, True, False, 1.0)

    def test_earlier_release_uses_only_its_published_box_profiles(self):
        from benchmarks.box.report import registration
        from .landfall import trim_box

        totals = {
            name: sum(r.valid for r in rows.values())
            for name, _, rows in trim_box(registration())
        }
        self.assertEqual(
            totals,
            {
                "Trim Deep": 1088,
                "Trim Cruise": 1060,
                "Trim Scout": 901,
                "Trim Sprint": 439,
            },
        )

    def test_report_data_cannot_close_the_script_element(self):
        from .landfall import render

        html = render(["</script><script>"], {"scores": ["</script><script>"]})
        self.assertNotIn("</script><script>", html)
        self.assertNotIn("@@OBSERVATIONS@@", html)
        self.assertNotIn("@@EXPERIMENTS@@", html)
        self.assertEqual(html.count(r"\u003c/script>\u003cscript>"), 2)


class Tandem(unittest.TestCase):
    def test_scheduling_keeps_the_roster_and_cannot_assign_a_case_twice(self):
        from benchmarks.box.judge import schedule

        pairs = {("p", "a"), ("p", "c"), ("q", "b"), ("q", "z")}
        self.assertEqual(schedule(pairs, [], []), ([], [], sorted(pairs)))
        batch, split, ordinary = schedule(pairs, ["p/c"], ["q/b"])
        self.assertEqual(batch, [("q", "b")])
        self.assertEqual(split, [("p", "c")])
        self.assertEqual(ordinary, [("p", "a"), ("q", "z")])
        with self.assertRaises(ValueError):
            schedule(pairs, ["p/a"], ["p/a"])
        with self.assertRaises(ValueError):
            schedule(pairs, [], ["p/b"])

    def test_ranks_are_paired_by_case_and_not_by_pose(self):
        from benchmarks.box.report import Case, Score
        from .crossbeam import compare, identical_first

        a = Score("a" * 64, True, True, False)
        b = Score("b" * 64, True, True, False)
        invalid = Score("c" * 64, True, False, False)
        absent = Score("", False, False, True)
        controls = {0: [a], 1: [invalid], 2: [absent], 3: [invalid, b]}
        trials = {0: [b], 1: [invalid, a, a], 2: [absent], 3: [invalid, b]}
        cases = {i: Case("f", str(i // 2), "s") for i in controls}
        record = identical_first(controls, trials)
        self.assertEqual(
            record, dict(n=4, identical=2, different=1, missing=1, changed_hits=0)
        )
        groups = {"a": controls, "b": trials}
        rows = compare(cases, groups, [("a", "b")], repeats=80)
        self.assertEqual([r["after"] for r in rows], [1, 3, 3, 3])
        self.assertEqual([r["gained"] for r in rows], [0, 1, 1, 1])
        self.assertEqual(rows[1]["delta_pp"], 25)
        with self.assertRaises(ValueError):
            compare(cases, groups, [("a", "a")], repeats=80)
        del trials[2]
        with self.assertRaises(ValueError):
            compare(cases, groups, [("a", "b")], repeats=80)

    def test_shortlist_requires_joint_success_and_exact_file_order(self):
        import csv
        import gzip
        from hashlib import sha256

        from benchmarks.box.judge import COLUMNS
        from benchmarks.pareto.run import molecule
        from .shortlist import counts, load, verify

        with TemporaryDirectory() as d:
            root = Path(d)
            dest = root / "trial" / "p"
            (dest / "first").mkdir(parents=True)
            poses = [f"L\nrank {i}\nM  END\n$$$$\n" for i in (1, 2, 3)]
            path = dest / "first" / "c.sdf"
            path.write_text("".join(poses))
            receipt = dict(
                sha256=sha256(path.read_bytes()).hexdigest(), selected=[5, 4, 0]
            )
            (dest / "c.json").write_text(
                json.dumps(dict(panel="p", case="c", methods=dict(first=receipt)))
            )
            hashes = [sha256(molecule(x).encode()).hexdigest() for x in poses]
            rows = [
                ("p", "c", "trial/first", 1, hashes[0], 1, "1" * 19 + "0", 1, 0, ""),
                ("p", "c", "trial/first", 2, hashes[1], 3, "1" * 20, 0, 0, ""),
                ("p", "c", "trial/first", 3, hashes[2], 2, "1" * 20, 1, 1, ""),
            ]
            table = root / "records.gz"
            cases = {("p", "c"): None}

            def scored(values):
                with gzip.open(table, "wt", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(COLUMNS)
                    writer.writerows(values)
                return load(table, cases)

            results = scored(rows)
            verify(results, root)
            report = counts(results["trial/first"], cases)
            self.assertEqual(report["hit"], {1: 0, 3: 1, 5: 1, 9: 1})
            self.assertEqual(report["near"][1], 1)
            strict = counts(load(table, cases, cutoff=1.0)["trial/first"], cases)
            self.assertEqual(strict["near"][9], 1)
            self.assertEqual(strict["hit"][9], 0)
            with self.assertRaises(ValueError):
                load(table, cases, cutoff=2.1)
            subset = scored(rows[:2])
            self.assertEqual(counts(subset["trial/first"], cases)["hit"][9], 0)
            with self.assertRaises(ValueError):
                verify(subset, root)
            with self.assertRaises(ValueError):
                scored(rows[1:])
            with self.assertRaises(ValueError):
                scored(rows + rows[:1])

    def test_ratio_includes_timeouts_and_preserves_pairing(self):
        from types import SimpleNamespace

        rows = {}
        cases = {}
        for i, duration in enumerate((1, 2, 3, 25, 300)):
            rows[i] = dict(
                gnina=dict(
                    seconds=duration,
                    cpu_seconds=duration * 0.9,
                    error="timeout" if duration == 300 else "",
                ),
                trial=dict(seconds=duration / 5, cpu_seconds=duration * 0.1),
            )
            cases[i] = SimpleNamespace(family=i // 3, group=i % 3)
        speed = ratios(cases, rows, "trial", repeats=2111)
        self.assertAlmostEqual(speed["seconds"]["gnina_over_method"], 5)
        self.assertEqual(speed["seconds"]["shorter"], 5)
        for bound in speed["cpu_seconds"]["interval"]:
            self.assertAlmostEqual(bound, 9)
        # A ratio of totals gives the longer command its full weight.
        rows[4]["trial"]["seconds"] = 300
        speed = ratios(cases, rows, "trial", repeats=2111)
        self.assertAlmostEqual(speed["seconds"]["gnina_over_method"], 331 / 306.2)
        self.assertEqual(speed["seconds"]["shorter"], 4)
        del rows[4]
        with self.assertRaises(ValueError):
            ratios(cases, rows, "trial")

    def test_balanced_rotation(self):
        for n in range(1, 4):
            models = ["safeguard", "steered", "skiff"][:n]
            orders = tandem.schedule(models)
            for slot in range(n + 1):
                counts = Counter(orders[i % len(orders)][slot] for i in range(2772))
                self.assertEqual(set(counts), {"gnina", *models})
                self.assertEqual(len(set(counts.values())), 1)
            self.assertEqual(len(orders), len(set(orders)))
        for invalid in ([], ["other"], ["gnina"], ["skiff", "skiff"]):
            with self.assertRaises(ValueError):
                tandem.schedule(invalid)

    def test_clock_and_file_validation(self):
        row = dict(
            pose="digest",
            started="2026-01-01T00:00:01+00:00",
            cpu="1",
            seconds="5",
            cpu_seconds="4",
            status="0",
            error="",
        )
        second = dict(row, started="2026-01-01T00:00:07+00:00")
        sequence = ("gnina", "safeguard")

        def check(b):
            verify_pair({"gnina": row, "safeguard": b}, sequence, [0, 1])

        check(second)
        check(dict(second, error="timeout", pose="", status="-9"))
        for change in (
            dict(cpu=0),
            dict(started=row["started"]),
            dict(error="timeout"),
            dict(seconds="nan"),
            dict(cpu_seconds="-1"),
            dict(pose=""),
            dict(status=1),
        ):
            with self.assertRaises(ValueError):
                check(dict(second, **change))

    def test_control_preserves_the_first_sdf_block(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            folder = path / "gnina"
            (folder / "panel/first").mkdir(parents=True)
            (path / "box.json").write_text("[[1,2,3],[16,18,21]]")
            launcher = path / "invalid.py"
            launcher.write_text("raise AssertionError")
            with self.assertRaises(ValueError):
                tandem.command_builder(launcher)
            first = "A\nfirst\nM  END\n$$$$\n"
            content = first + first.replace("first", "second")

            def invoke(cmd, env, timeout):
                self.assertEqual(timeout, 300)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertTrue(all(env[k] == "1" for k in tandem.THREAD_VARS))
                cmd.write_text(content)
                return {"status": 0}, b""

            def build(engine, tools, source, pdbqt, destination, center, size):
                self.assertEqual(engine, "ensemble")
                self.assertEqual(source, path)
                self.assertEqual((center, size), ([1, 2, 3], [16, 18, 21]))
                return destination / "out.sdf"

            def trial(key):
                return tandem.gnina(
                    ("panel", key, path),
                    launcher=launcher,
                    tools=path,
                    folder=folder,
                    libraries=[],
                )[2]

            with (
                patch.object(tandem, "command_builder", return_value=build),
                patch.object(tandem.measured, "launch", side_effect=invoke),
            ):
                self.assertIsNone(trial("good"))
                self.assertEqual((folder / "panel/first/good.sdf").read_text(), content)
                rec = json.loads((folder / "panel/good.json").read_bytes())
                self.assertEqual(rec["methods"]["first"]["selected"], [0, 1])
                expected = tandem.sha256(tandem.molecule(first).encode()).hexdigest()
                self.assertEqual(rec["methods"]["first"]["pose"], expected)
                for count, malformed in enumerate(
                    ("", first * 10, first.rstrip("$\n"))
                ):
                    content = malformed
                    self.assertEqual(trial(str(count)), "invalid-sdf")


if __name__ == "__main__":
    unittest.main()
