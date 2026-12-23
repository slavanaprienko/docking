"""File-level tests using the source distribution and native refiner."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rdkit import Chem
import torch

ROOT = Path(__file__).resolve().parents[2]


class FileDockTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name) / "out"

    def invoke(self, device, *extra):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "docking.native",
                "--device",
                device,
                "--receptor",
                "benchmarks/structures/3PTB.cif",
                "--chain",
                "A",
                "--cocrystal-instance",
                "C",
                "--smiles",
                "CCO",
                "--out-dir",
                str(self.out),
                "--starts",
                "8",
                "--modes",
                "2",
                "--threads",
                "1",
                *extra,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )

    def check_files(self, device):
        run = self.invoke(device)
        self.assertEqual(run.returncode, 0, run.stderr)
        meta = json.loads((self.out / "run.json").read_text())
        self.assertEqual(meta["device"], device)
        self.assertEqual(meta["pose_ranker"], "Contest")
        with (self.out / "scores.tsv").open() as stream:
            (row,) = csv.DictReader(stream, delimiter="\t")
        poses = list(Chem.SDMolSupplier(str(self.out / row["pose_file"])))
        self.assertEqual(len(poses), int(row["poses"]))
        self.assertGreater(len(poses), 0)
        self.assertAlmostEqual(
            float(row["score"]), poses[0].GetDoubleProp("search_energy")
        )
        for i, mol in enumerate(poses, 1):
            self.assertEqual(Chem.MolToSmiles(mol), "CCO")
            self.assertEqual(mol.GetIntProp("rank"), i)
            self.assertTrue(mol.GetConformer().Is3D())

    def test_cpu(self):
        self.check_files("torch-cpu")

    def test_cuda(self):
        if torch.cuda.is_available():
            self.check_files("cuda")
        else:
            run = self.invoke("cuda")
            self.assertEqual(run.returncode, 2)
            self.assertIn("CUDA is unavailable", run.stderr)
            self.assertFalse(self.out.exists())

    def test_mixed(self):
        run = self.invoke("torch-cpu", "--scores-only", "--smiles", "broken")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertFalse((self.out / "poses").exists())
        meta = json.loads((self.out / "run.json").read_text())
        self.assertEqual((meta["docked"], meta["requested"]), (1, 2))
