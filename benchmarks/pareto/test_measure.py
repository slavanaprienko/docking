"""Small offline tests for treatment routing and the evaluation boundary."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from . import library, run, score


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_one_starting_box(self):
        (self.root / "box.json").write_text("[[1,2,3],[20,21,22]]")
        for label in ("v015", "s32", "s16", "q16", "n4", "w1"):
            guided = run.arguments(self.root, Path("marker.sdf"), label, Path("out"))
            self.assertEqual(guided[-2:], ["--site", "marker.sdf"])
            for flag in ("--modes", "--threads"):
                self.assertEqual(guided[guided.index(flag) + 1], "1")
            if label == "v015":
                self.assertNotIn("--profile", guided)
                self.assertNotIn("--search-budget", guided)
                continue
            box = run.arguments(self.root, Path("marker.sdf"), label + "-box", Path("out"))
            self.assertEqual(box, run.arguments(self.root, None, label, Path("out")))
            self.assertEqual(guided[:-2], box[:-8])
            self.assertEqual(box[-8:], ["--center", "1", "2", "3", "--size", "20", "21", "22"])
        for code in ("s0", "n3", "n", "v015-box", "q01", "w4-box-box", "bad"):
            with self.assertRaises(ValueError):
                run.recipe(code)

    def test_shadow_receipts(self):
        methods = score.methods(dict(treatments=["q16", "w1"], cold=False, shadow=["w1"]))
        self.assertEqual(len(methods), 11)
        self.assertEqual(methods["w1-archive"], "w1")
        self.assertEqual(methods["w1-rigging"], "w1")
        self.assertEqual(methods["q16-archive"], "q16")
        self.assertEqual(score.methods(dict(treatments=["q16"], cold=True, shadow=[])), {"q16": "q16"})

    def test_prediction_integrity(self):
        path = self.root / "one.sdf"
        failed = dict(status=1, files={})
        self.assertIsNone(score.checked_prediction(path, failed, "n4"))
        sdf = "Query\n    RDKit\n\nxyz\nM  END\n$$$$\n"
        path.write_text(sdf)
        ok = dict(status=0, files={"n4": run.sha(path)})
        self.assertEqual(score.checked_prediction(path, ok, "n4"), run.molecule(sdf.replace("Query", "X")))
        self.assertNotEqual(run.molecule(sdf.replace("xyz", "yxz")), run.molecule(sdf))
        with self.assertRaises(ValueError):
            score.checked_prediction(path, failed, "n4")
        path.write_text(sdf + sdf)
        with self.assertRaises(ValueError):
            score.checked_prediction(path, ok, "n4")
        with self.assertRaises(ValueError):
            run.molecule(path.read_text())

    def test_grouping_requires_equal_marker(self):
        for name in ("protein.pdb", "box.json"):
            (self.root / name).write_text(name)
        first, second = (self.root / name for name in ("a", "b"))
        first.write_text("A")
        second.write_text("B")
        items = [("p", str(i), self.root, site)
                 for i, site in enumerate((None, first, second, None, first))]
        groups = library.groups(items)
        self.assertEqual({tuple(c[1] for c in group) for group in groups}, {("0", "3"), ("1", "4")})

    def test_rejects_early_evaluation_and_different_inputs(self):
        a, b = self.root / "a", self.root / "b"
        a.mkdir()
        b.mkdir()
        opts = SimpleNamespace(study=a, reference=b)
        for d in (a, b):
            (d / "study.json").write_text(json.dumps(dict(cases=2, per_panel=0, panel_sha256={},
                                                          site_sha256=d.name)))
        with self.assertRaisesRegex(ValueError, "Finish"):
            score.studies(opts)
        for d in (a, b):
            (d / "finished").touch()
        with self.assertRaisesRegex(ValueError, "site_sha256"):
            score.studies(opts)

    def test_index_preserves_group_membership_and_failures(self):
        spec = dict(batches=1, cases=2, panel_sha256={}, site_sha256="x",
                    per_panel=0, treatments=["n4"])
        (self.root / "study.json").write_text(json.dumps(spec))
        (self.root / "finished").touch()
        (self.root / "receipts").mkdir()
        cases = ["a/x", "b/y"]
        batch = sha256("\n".join(cases).encode()).hexdigest()[:16]
        path = self.root / "receipts" / (batch + ".json")
        record = [dict(cases=cases, batch=batch, engine="n4", poses=["abc", None])]
        path.write_text(json.dumps(record))
        self.assertEqual(score.library_index(self.root, spec), {("a", "x"): {"n4": "abc"},
                                                              ("b", "y"): {"n4": None}})
        record[0]["cases"].reverse()
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "identity"):
            score.library_index(self.root, spec)
