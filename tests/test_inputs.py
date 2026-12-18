"""Exercise the public mixed-format docking command with the native engine."""

import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
BEN = ROOT / "benchmarks/components/BEN.cif"
TRYPSIN = ROOT / "benchmarks/structures/3PTB.cif"
NATIVE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))
BOND_TABLE = """@<TRIPOS>MOLECULE
ethyne
4 3 0 0 0
SMALL
NO_CHARGES
@<TRIPOS>ATOM
1 C1 0.000 0.000 0.000 C.1 1 LIG 0.000
2 C2 1.200 0.000 0.000 C.1 1 LIG 0.000
3 H1 -1.060 0.000 0.000 H 1 LIG 0.000
4 H2 2.260 0.000 0.000 H 1 LIG 0.000
@<TRIPOS>BOND
1 1 2 3
2 1 3 1
3 2 4 1
"""


@unittest.skipUnless(NATIVE.is_file(), "Build fixed-dock or set FIXED_DOCK_TEST_BINARY.")
class MixedInputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def invoke(self, receptor, *args, code=0, site=("--center", "-1.7591", "14.4610", "16.9158")):
        destination = self.directory / "out"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "fixed_dock", "--native", str(NATIVE.resolve()),
             "--receptor", str(receptor), "--chain", "A", *site, "--out-dir", str(destination),
             "--threads", "1", *map(str, args)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
        return destination

    def test_pdb_and_mixed_ligand_library(self):
        receptor = self.directory / "protein.pdb"
        structure = gemmi.read_structure(str(TRYPSIN))
        structure.write_pdb(str(receptor))
        smi = self.directory / "ligands.smi.gz"
        with gzip.open(smi, "wt") as stream:
            stream.write("SMILES ID\nNC(=N)c1ccccc1 first ligand\ninvalid!! malformed\n")
        sdf = self.directory / "molecules.sdf"
        mol = Chem.AddHs(Chem.MolFromSmiles("NC(=N)c1ccccc1"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=14), 0)
        mol.SetProp("_Name", "SDF 3D")
        two_d = Chem.MolFromSmiles("CCO")
        AllChem.Compute2DCoords(two_d)
        two_d.SetProp("_Name", "SDF 2D")
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)
            writer.write(two_d)
        mold = self.directory / "single.mol"
        Chem.MolToMolFile(mol, str(mold))
        mol2 = self.directory / "single.mol2"
        mol2.write_text(BOND_TABLE)
        out = self.invoke(receptor, "--ligand", smi, "--ligand", sdf, "--ligand", mold,
                          "--ligand", mol2, "--ligand", BEN, "--keep-prepared", code=1)
        with (out / "scores.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([r["status"] for r in rows], ["docked", "preparation_failed"] + ["docked"] * 5)
        self.assertEqual([r["preparation"] for r in rows[:5]],
                         ["embedded", "", "supplied-3d", "embedded", "supplied-3d"])
        self.assertEqual(rows[0]["id"], "first ligand")
        self.assertEqual(rows[2]["pose_file"], "poses/ligand-2-poses.cif")
        self.assertTrue((out / rows[2]["pose_file"]).is_file())
        self.assertEqual(len(gemmi.cif.read_file(str(out / "prepared/library.cif"))), 6)
        self.assertEqual(json.loads((out / "run.json").read_text())["docked"], 6)

    def test_mmcif_cocrystal_center_and_scores_only(self):
        out = self.invoke(TRYPSIN, "--smiles", "NC(=N)c1ccccc1", "--scores-only",
                          site=("--cocrystal-instance", "C"))
        report = json.loads((out / "run.json").read_text())
        self.assertAlmostEqual(report["center"][0], -1.7591, places=3)
        self.assertEqual(report["docked"], 1)
        self.assertFalse((out / "poses").exists())

    def test_missing_chain_is_rejected_before_writing(self):
        output = self.invoke(TRYPSIN, "--chain", "nonexistent", "--ligand", BEN, code=2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
