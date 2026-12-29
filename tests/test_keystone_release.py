"""Check the distributed Truss entry points and the frozen inference code."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from research.tributary.kit import load
from research.tributary.snapshot import ROOT, snapshot
from research.keystone.validation.freeze import FILES


class Distribution(unittest.TestCase):
    def test_evaluation_digest(self):
        expected = load(ROOT / "research/keystone/evidence/freeze.json")
        self.assertGreater(len(snapshot(expected, FILES)), 0)
        with self.assertRaisesRegex(ValueError, "Changed evaluation file"):
            expected["files"]["bin/truss"] = "0" * 64
            snapshot(expected, FILES)

    def test_help_without_chemistry(self):
        result = subprocess.run(
            [sys.executable, "-BS", str(ROOT / "bin/docking"), "truss", "--help"],
            text=True,
            capture_output=True,
            cwd=ROOT.parent,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("protein query box output", result.stdout)

    def test_one_pose_from_both_paths(self):
        from rdkit import Chem

        try:
            from docking.keystone import _key, _skin, _trellis
            from docking.tributary import _rill
        except ImportError as exc:
            self.skipTest(str(exc))
        self.assertTrue(all(x.__file__ for x in (_rill, _key, _skin, _trellis)))
        base = ROOT / "examples/jade"
        inputs = [str(base / k) for k in ("receptor.pdb", "query.sdf", "box.json")]
        with TemporaryDirectory() as tmp:
            poses = []
            for entry in (["truss"], ["docking", "truss"]):
                out = Path(tmp) / f"test {entry[0]}.sdf"
                args = [
                    sys.executable,
                    "-B",
                    str(ROOT / "bin" / entry[0]),
                    *entry[1:],
                    *inputs,
                    str(out),
                ]
                subprocess.run(args, cwd=tmp, check=True)
                poses.append(out.read_bytes())
                result = subprocess.run(args, cwd=tmp, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"already exists", result.stderr)
                self.assertEqual(poses[-1], out.read_bytes())
            self.assertEqual(*poses)
            predictions = list(Chem.SDMolSupplier(str(out)))
            self.assertEqual(len(predictions), 1)
            self.assertTrue(predictions[0].GetConformer().Is3D())
            start = Chem.SDMolSupplier(inputs[1])[0]
            self.assertEqual(Chem.MolToSmiles(start), Chem.MolToSmiles(predictions[0]))
