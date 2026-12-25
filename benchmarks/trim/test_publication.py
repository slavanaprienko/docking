"""Guard the recorded predictions and public graphs against silent mismatches."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from benchmarks.box.judge import blocks
from benchmarks.pareto.run import molecule
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import Case, Outcome
from .__main__ import check_readme
from .collect import first_poses
from .config import CONTROLS, PANELS_BY_NAME, PRESETS
from .graphics import interactive, reference
from .ledger import Study
from .report import compact, report
from .results import comparison, tables


class FirstPoseExport(unittest.TestCase):
    def test_keep_only_the_measured_first_pose(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            src = root / "raw" / "n4"
            dst = root / "sealed" / "n4"
            (src / "astex/first").mkdir(parents=True)
            (src / "study.json").write_text(json.dumps({"panels": ["astex"]}))
            (src / "finished").write_text("2")
            first = "title\n1\nM  END\n>  <rank>\n1\n\n$$$$\n"
            second = "title\n2\nM  END\n$$$$\n"
            original = src / "astex/first/entry.sdf"
            original.write_text(first + second)
            meta = {"methods": {"first": {"sha256": sha(original), "selected": [7, 1]}}}
            (src / "astex/entry.json").write_text(json.dumps(meta))
            rows = [
                dict(
                    method="n4",
                    panel="astex",
                    case="entry",
                    pose=sha256(molecule(first).encode()).hexdigest(),
                    error="",
                ),
                dict(method="n4", panel="astex", case="missing", pose="", error="timeout"),
            ]
            first_poses(src.parent, dst.parent, ["n4"], rows)
            item = json.loads((dst / "astex/entry.json").read_text())
            record = item["methods"]["first"]
            self.assertEqual(record["selected"], [7])
            self.assertEqual(record["all_poses_sha256"], sha(original))
            self.assertEqual(blocks(dst, "astex", "entry", "first", item, 1), [molecule(first)])
            failure = json.loads((dst / "astex/missing.json").read_text())
            self.assertEqual(blocks(dst, "astex", "missing", "first", failure, 1), [None])
            with self.assertRaisesRegex(ValueError, "First pose"):
                first_poses(src.parent, root / "bad", ["n4"], [dict(rows[0], pose="0" * 64)])
            original.write_text(first + first)
            with self.assertRaisesRegex(ValueError, "Full prediction"):
                first_poses(src.parent, root / "altered", ["n4"], rows)


class Publication(unittest.TestCase):
    def setUp(self):
        cases = {("astex", str(i)): Case("astex", "occupied", str(i)) for i in range(10)}
        values = {}
        for i, method in enumerate(PRESETS + CONTROLS):
            values[method] = {
                key: Outcome(True, int(key[1]) < 7 - i % 6, (i + 1) / 5, "a" * 64, "") for key in cases
            }
        self.study = Study(
            cases, {p: list(cases) for p in PANELS_BY_NAME}, values, {"processor": "CPU", "lanes": [0]}
        )
        self.groups = tables(comparison(self.study))

    def test_show_each_result_once(self):
        texts = compact(self.groups)
        markdown = report(self.study, self.groups, repeats=10)
        check_readme(markdown, self.groups)
        for changed in (markdown.replace(texts[0], ""), markdown + texts[1]):
            with self.assertRaisesRegex(ValueError, "README"):
                check_readme(changed, self.groups)

    def test_graph_requires_paired_cases(self):
        chosen = self.groups["occupied"]
        xml = ElementTree.fromstring(reference(chosen))
        self.assertEqual(xml.attrib["role"], "img")
        with self.assertRaises(ValueError):
            reference({**chosen, "w1": replace(chosen["w1"], guided=9)})

    def test_interactive_matches_data_and_escapes_html(self):
        html = interactive(self.groups, "CPU <one> & two")
        self.assertNotIn("{{", html)
        self.assertIn("CPU &lt;one&gt; &amp; two", html)
        data = json.loads(html.split('id="evidence">')[1].split("</script>")[0])
        self.assertEqual(data.keys(), self.groups.keys())
        for panel, payload in data.items():
            rows = {r["key"]: r for r in payload["rows"]}
            self.assertEqual(rows.keys(), self.groups[panel].keys())
            self.assertEqual(rows["w1"]["hits"], self.groups[panel]["w1"].hits)
            self.assertIn("--box-only", rows["w1-box"]["flags"])
            self.assertNotIn("--box-only", rows["w1"]["flags"])
            self.assertFalse(rows["smina"]["trim"])
