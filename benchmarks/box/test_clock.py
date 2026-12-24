"""Tests for pairing, timing, and evidence integrity without running a dock."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.pareto.run import order
from benchmarks.pareto.stage import sha
from .elapsed import records, summarize


class MatchedCommands(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.methods = ("new", "prior")
        for arm in self.methods:
            path = self.root / arm
            (path / "panel" / "first").mkdir(parents=True)
            (path / "finished").write_text("2")
            (path / "study.json").write_text(
                json.dumps(
                    dict(
                        methods=["first"],
                        modes=1,
                        threads=1,
                        seed=17,
                        lanes=[3, 7],
                        settings="w1-box",
                        rows=[["panel", "a"], ["panel", "b"]],
                    )
                )
            )
        for i, key in enumerate(("a", "b")):
            for n, arm in enumerate(sorted(self.methods, key=lambda a: order(f"panel/{key}/{a}"))):
                path = self.root / arm / "panel"
                f = path / "first" / (key + ".sdf")
                f.write_text(arm + key)
                row = dict(
                    order=n,
                    panel="panel",
                    case=key,
                    cpu=[3, 7][i],
                    seconds=2.0 + i,
                    cpu_seconds=1.0 + i,
                    status=0,
                    methods={"first": dict(selected=[0], sha256=sha(f))},
                )
                if arm == "prior" and key == "b":
                    row.update(error="timeout", methods={}, status=1)
                (path / (key + ".json")).write_text(json.dumps(row))

    def read(self):
        return list(records(self.root, self.methods, pilot=True))

    def test_speed_uses_the_same_successful_inputs_and_also_reports_failures(self):
        values = summarize(self.read())
        self.assertEqual(values["prior"]["failed"], 1)
        self.assertEqual(values["new"]["common_successes"], 1)
        self.assertEqual(values["new"]["mean_s"], 2.0)
        self.assertEqual(values["new"]["all_attempts_mean_s"], 2.5)

    def test_detects_changed_poses_and_different_cores(self):
        f = self.root / "new/panel/a.json"
        old = f.read_text()
        f.write_text(json.dumps(dict(json.loads(old), cpu=7)))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.read()
        f.write_text(old)
        (self.root / "new/panel/first/a.sdf").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.read()

    def test_partial_runs_need_explicit_pilot_flag(self):
        with self.assertRaisesRegex(ValueError, "full panel"):
            list(records(self.root, self.methods))
