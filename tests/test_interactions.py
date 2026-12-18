"""Check receptor identity mapping, contact frequencies and partial tool failures."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import gemmi
from rdkit import Chem

from benchmarks.run import ATOM_FIELDS
from fixed_dock import interactions as report


ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))


def receptor(path):
    document = gemmi.cif.Document()
    block = document.add_new_block("test")
    polymers = block.init_loop("_entity_poly.", ["entity_id", "type"])
    polymers.add_row(["1", "polypeptide(L)"])
    atoms = block.init_loop("_atom_site.", ATOM_FIELDS)
    for line in (
        "ATOM C CA ALA AA 1 8 A 8 0 0 0.4 1 Q 81 B",
        "ATOM C CA ALA AA 1 8 B 4 0 0 0.6 1 Q 81 B",
        "ATOM H HA ALA AA 1 8 . 1 0 0 1 1 Q 81 B",
        "ATOM O O ALA AA 1 8 . 5 0 0 1 1 Q 81 B",
        "ATOM C CA ALA BB 1 8 . 2 0 0 1 1 Y 81 B",
        "HETATM Zn ZN ZN ZZ 2 . . 3 0 0 1 1 Q 999 ?",
        "HETATM O O HOH WW 3 . . 2 0 0 1 1 Q 901 ?",
        "ATOM N N GLY AA 1 9 . 1 0 0 1 2 Q 82 ?",
    ):
        atoms.add_row(line.split())
    document.write_file(str(path))


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class TestContacts(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.path = self.folder / "receptor.cif"
        receptor(self.path)

    def test_label_chain_metal_insertion_and_boundary(self):
        atoms = report.receptor_sites(self.path, "AA")
        self.assertEqual([s[2] for _, s in atoms], ["CA", "O", "ZN"])
        self.assertEqual(atoms[0][0], report.Residue("AA", "8", "B", "Q", "81", "ALA", "protein"))
        mol = Chem.MolFromSmiles("C")
        mol.GetAtomWithIdx(0).SetProp("ccd_name", "C1")
        mol = report.place(mol, [[0., 0., 0.]])
        hits = report.distances(atoms, 4.)(mol)
        self.assertEqual(hits[0][2:], ("CA", "C1", 4.))
        self.assertEqual(hits[1][1].kind, "metal")
        self.assertEqual(len(report.distances(atoms, 3.9)(mol)), 1)

    def test_reverse_mapping_is_unambiguous(self):
        lines, mapping = report.protein_pdb(report.receptor_sites(self.path, None))
        self.assertEqual([s[21] for s in lines], ["A", "A", "B"])
        self.assertEqual(report.resolve(mapping, "B", 2, "ALA").auth_chain, "Y")
        with self.assertRaises(ValueError):
            report.resolve(mapping, "B", 2, "PHE")

    def test_missing_prepared_data_and_escaping_paths(self):
        with self.assertRaisesRegex(ValueError, "keep-prepared"):
            report.analyze(SimpleNamespace(run=self.folder))
        with self.assertRaisesRegex(ValueError, "inside"):
            list(report.poses(self.folder, {"pose_file": "../ligand.cif"}, None, None))
        with self.assertRaisesRegex(ValueError, "scores-only"):
            list(report.poses(self.folder, {"pose_file": ""}, None, None))

    @skipUnless(ENGINE.is_file(), "Build the native engine")
    def test_pose_counts_and_optional_tool_errors(self):
        run = self.folder / "run"
        subprocess.run([sys.executable, "-m", "fixed_dock", "--native", str(ENGINE),
                        "--receptor", str(ROOT / "benchmarks/structures/3HS4.cif"),
                        "--cocrystal-instance", "D", "--smiles", "NC(=N)c1ccccc1",
                        "--smiles", "CCO", "--modes", "3", "--threads", "1", "--starts", "12",
                        "--keep-prepared", "--out-dir", str(run)], cwd=ROOT, check=True, capture_output=True)
        args = SimpleNamespace(run=run, index=[1], modes=2, cutoff=4., ph=7., plip=True, prolif=True,
                               pdb2pqr="pdb2pqr", out_dir=self.folder / "report")
        atoms = report.receptor_sites(run / "prepared/receptor.cif", None)
        event = ("salt_bridge", atoms[0][0], "", "", "")
        with patch.object(report, "plip_tool", return_value=lambda mol: [event, event]), \
                patch.object(report, "prolif_tool", side_effect=ImportError("unavailable")):
            summary = report.analyze(args)
        self.assertEqual(summary["analyzed_poses"], {"distance": 2, "plip": 2})
        self.assertEqual(summary["errors"][0]["stage"], "setup")
        self.assertEqual(summary["ligands"], 1)
        self.assertGreater(summary["metal_atoms"], 0)
        self.assertEqual(json.loads((args.out_dir / "summary.json").read_text()), summary)
        rows = table(args.out_dir / "frequencies.tsv")
        contacts = [r for r in rows if r["method"] == "plip"]
        self.assertEqual(len(contacts), 1)
        self.assertEqual(contacts[0]["poses_with_contact"], "2")
        self.assertEqual(float(contacts[0]["fraction"]), 1.)
        self.assertEqual({r["index"] for r in rows}, {"1"})
        self.assertTrue(any(r["method"] == "distance" for r in rows))
        with self.assertRaisesRegex(ValueError, "docked ligand"):
            report.load_rows(run, [3])
