"""Exercise both Jade entry points from outside the package."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Distribution(unittest.TestCase):
    def test_help_without_chemistry(self):
        result = subprocess.run(
            [sys.executable, "-BS", str(ROOT / "bin/docking"), "jade", "--help"],
            text=True,
            capture_output=True,
            cwd=ROOT.parent,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("protein query box output", result.stdout)

    def test_jade_paths_and_identity(self):
        from rdkit import Chem

        try:
            from docking.tributary import _rill
        except ImportError as error:
            self.skipTest(str(error))
        self.assertTrue(_rill.__file__)
        base = ROOT / "examples/jade"
        inputs = [str(base / k) for k in ("receptor.pdb", "query.sdf", "box.json")]
        with TemporaryDirectory() as d:
            files = []
            for name, args in (("jade", []), ("docking", ["jade"])):
                cmd = [
                    sys.executable,
                    "-B",
                    str(ROOT / "bin" / name),
                    *args,
                    *inputs,
                    name + ".sdf",
                    "--explain",
                    name + ".json",
                ]
                subprocess.run(cmd, cwd=d, check=True)
                pose, info = (Path(d) / (name + ext) for ext in (".sdf", ".json"))
                files.append((pose.read_bytes(), info.read_bytes()))
                result = subprocess.run(cmd, cwd=d, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(files[-1], (pose.read_bytes(), info.read_bytes()))
            self.assertEqual(files[0], files[1])
            pose = list(Chem.SDMolSupplier(str(pose)))
            self.assertEqual(len(pose), 1)
            original = Chem.SDMolSupplier(inputs[1])[0]
            self.assertEqual(Chem.MolToSmiles(original), Chem.MolToSmiles(pose[0]))
            details = json.loads(files[0][1])
            model = json.loads((ROOT / "docking/rapids/jade.json").read_text())
            self.assertEqual(details["candidate"], model["candidate"])
            self.assertTrue(1 <= details["candidates"] <= 288)
            self.assertAlmostEqual(
                sum(details["linear_terms"].values()), details["linear_score"]
            )
