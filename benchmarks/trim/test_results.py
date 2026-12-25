"""Exercise the two input policies and record checks with tiny constructed examples."""

import unittest
from dataclasses import replace

from benchmarks.pareto.run import order, recipe
from benchmarks.pareto.study import Case, Outcome
from .config import BOX, REFERENCE, CONTROLS, DEFAULTS, PRESETS, PANELS_BY_NAME, mode
from .ledger import Study, VERSION, scored, timings
from .profiles import select, summary
from .results import Result, comparison, frontier_keys, summarize, tables


class Receipts(unittest.TestCase):
    def setUp(self):
        self.tag = ("astex", "example")
        self.cases = {self.tag: Case("astex", "occupied", "family")}
        self.config = {"arms": ["w1", "w1-box"], "lanes": [2, 3]}
        self.rows = [
            dict(
                panel="astex",
                case="example",
                method=arm,
                settings=arm,
                order=str(i),
                cpu="2",
                guided=str(int(arm == "w1")),
                version=VERSION,
                pose=("a" if arm == "w1" else "b") * 64,
                rotors="3" if arm == "w1" else "",
                modes="9",
                error="",
                selector="" if arm == "w1" else "passage",
                seconds="1.2",
                cpu_seconds="1.1",
            )
            for i, arm in enumerate(sorted(self.config["arms"], key=lambda s: order(f"astex/example/{s}")))
        ]
        self.verified = [
            dict(
                panel="astex",
                case="example",
                method=r["method"] + "/first",
                rank="1",
                pose=r["pose"],
                checks="1" * 20,
                near="1",
                hit="1",
                rmsd="2.000",
                error="",
            )
            for r in self.rows
        ]

    def test_join_and_cutoff(self):
        calls, rotors = timings(self.rows, self.cases, self.config)
        self.assertEqual(rotors, {self.tag: 3})
        self.assertTrue(scored(self.verified, calls)["w1"][self.tag].hit)
        for change in (
            dict(rank="2"),
            dict(pose="d" * 64),
            dict(checks="0" + "1" * 19),
            dict(rmsd="2.00001"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                scored([dict(self.verified[0], **change), self.verified[1]], calls)
        with self.assertRaises(ValueError):
            scored(self.verified[:1], calls)

    def test_cpu_identity_reference_and_order(self):
        for patch in (
            dict(guided=str(1 - int(self.rows[0]["guided"]))),
            dict(cpu="3"),
            dict(order="1"),
            dict(version="old"),
            dict(settings="s32"),
            dict(modes="1"),
            dict(seconds="inf"),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                timings([dict(self.rows[0], **patch), self.rows[1]], self.cases, self.config)

    def test_misses_and_common_clock(self):
        other = ("astex", "other")
        data = {**self.cases, other: Case("astex", "apo", "family")}
        hit = Outcome(True, True, 1.2, "a" * 64, "")
        study = Study(
            data,
            {},
            {
                "w1": {self.tag: hit, other: replace(hit, seconds=2.0)},
                "smina": {
                    self.tag: Outcome(False, False, None, "", "preparation_failure"),
                    other: Outcome(False, False, 300.0, "", "engine_failure"),
                },
            },
            {},
        )
        result = summarize(study, list(data))
        self.assertEqual((result["w1"].hits, result["w1"].timed, result["w1"].mean), (2, 1, 2.0))
        s = result["smina"]
        self.assertEqual((s.n, s.hits, s.timed, s.mean, s.errors), (2, 0, 1, 300.0, 2))


class ProfileBrowser(unittest.TestCase):
    def setUp(self):
        self.rows = {
            k: Result(k, 100, h, h, 0, 80 if mode(k) == REFERENCE else 0, 100, t, t, t)
            for k, h, t in (
                ("q8", 39, 1.1),
                ("w1", 55, 2.5),
                ("n4", 48, 1.9),
                ("q8-box", 32, 1.15),
                ("n4-box", 38, 1.8),
                ("w1-box", 40, 2.4),
                ("w2-box", 41, 2.3),
                ("smina", 24, 40.0),
            )
        }

    def test_separate_frontiers(self):
        keys = frontier_keys(self.rows)
        self.assertIn("n4-box", keys)
        self.assertNotIn("w1-box", keys)
        self.assertIn("w1", keys)
        self.assertNotIn("smina", keys)
        self.assertEqual([r.key for r in select(self.rows, limit=2.0)], ["n4-box", "n4"])
        self.assertIn("--box-only", summary(self.rows, "main", policy=BOX, limit=2.0))
        for bad in (0.0, -1.0, float("nan"), float("inf"), 0.1):
            with self.assertRaises(ValueError):
                select(self.rows, limit=bad)
        no_refs = {k: replace(v, guided=0) for k, v in self.rows.items()}
        self.assertEqual({mode(r.key) for r in select(no_refs)}, {BOX})
        with self.assertRaisesRegex(ValueError, "no reference"):
            select(no_refs, policy=REFERENCE)

    def test_csv_identity_and_stale_rows(self):
        key = ("posex", "example")
        study = Study(
            {key: Case("posex", "occupied", "group")},
            {p: [key] for p in PANELS_BY_NAME},
            {k: {key: Outcome(True, True, 2.0, "f" * 64, "")} for k in (*PRESETS, *CONTROLS)},
            {},
        )
        text = comparison(study)
        data = tables(text)
        self.assertEqual(set(data["occupied"]), set(PRESETS + CONTROLS))
        for bad in (
            text.replace("Trim Deep", "Trim obsolete", 1),
            text.replace(",100.0000,", ",99.9999,", 1),
            text + text.splitlines()[1] + "\n",
            text.removesuffix("\n").rsplit("\n", 1)[0],
        ):
            with self.assertRaises(ValueError):
                tables(bad)

    def test_default_flags(self):
        # Avoid importing the chemistry stack when testing the offline browser.
        self.assertEqual(
            [recipe(k) for k in DEFAULTS],
            [
                ("sprint", "thirtysecond", False),
                ("scout", "eighth", False),
                ("cruise", "quarter", False),
                ("deep", "full", False),
            ],
        )
