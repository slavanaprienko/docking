"""Tiny ligand-state provider integration tests, without native docking."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from fixed_dock import ligand_states as cli
from fixed_dock._ring_states import enumerate_ring
from benchmarks.run import read_ccd_block

ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = os.environ.get("FIXED_DOCK_LEGACY_ROOT")
SMILES = "Cc1[nH]c(C[C@H](F)Cl)nc1"


def _run(work, module, output, args):
    env = dict(os.environ, TMPDIR=str(work), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    return subprocess.run([sys.executable, "-B", "-m", "fixed_dock.ligand_states", *args,
                           "--out-dir", str(output)], cwd=module, env=env, check=True,
                          capture_output=True, text=True)


def _rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _embedded():
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
    if AllChem.EmbedMolecule(mol, randomSeed=835) != 0:
        raise ValueError("Synthetic ligand embedding failed")
    return mol


class RingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_formats_repeatability_stereo_and_coordinates(self):
        mol = _embedded()
        sdf = self.path / "example.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)
        ccd = cli.write_ccd(mol, self.path, 6)
        doc = gemmi.cif.read_file(str(ccd))
        block = doc.sole_block()
        atoms = block.find("_chem_comp_atom.", ["atom_id"])
        old = atoms[0].str(0)
        for row in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2"]):
            for column in (0, 1):
                if row.str(column) == old:
                    row[column] = "CUSTOM"
        atoms[0][0] = "CUSTOM"
        doc.write_file(str(ccd))
        for name, args in (("smiles", ["--smiles", SMILES]), ("sdf", ["--ligand", str(sdf)]),
                           ("ccd", ["--ligand", str(ccd)])):
            output = self.path / name
            _run(self.path, ROOT, output, ["--method", "ring", *args])
            rows = _rows(output / "states.tsv")
            self.assertEqual([row["methods"] for row in rows], ["input", "ring"])
            self.assertEqual(len({row["smiles"] for row in rows}), 2)
            self.assertEqual({row["charge"] for row in rows}, {"0"})
            self.assertEqual(len({row["hydrogens"] for row in rows}), 1)
            self.assertTrue(all("@" in row["smiles"] for row in rows))
            blocks = gemmi.cif.read_file(str(output / "states.cif"))
            parent, alternative = [cli.heavy(read_ccd_block(b)[0]) for b in blocks]
            self.assertEqual(cli.skeleton(parent), cli.skeleton(alternative))
            for a, b in zip(parent.GetAtoms(), alternative.GetAtoms(), strict=True):
                self.assertEqual(a.GetProp("ccd_name"), b.GetProp("ccd_name"))
                self.assertEqual(a.GetChiralTag(), b.GetChiralTag())
            if name == "ccd":
                self.assertEqual(parent.GetAtomWithIdx(0).GetProp("ccd_name"), "CUSTOM")
            np.testing.assert_array_equal(parent.GetConformer().GetPositions(),
                                          alternative.GetConformer().GetPositions())
            repeated = self.path / (name + "-repeat")
            _run(self.path, ROOT, repeated, ["--method", "ring", *args])
            for path in output.iterdir():
                self.assertEqual(path.read_bytes(), (repeated / path.name).read_bytes())

    def test_only_new_unspecified_terminal_carbonyl_marker_is_ignored(self):
        from fixed_dock._ring_states import _enumerator_stereo, _stereo

        for smiles, equal in (("CC(=O)C", True), ("O=CN", True), ("CC=CC", False),
                              ("CN=CC", False), ("F/C=C/F", False)):
            with self.subTest(smiles=smiles):
                original = Chem.MolFromSmiles(smiles)
                candidate = Chem.Mol(original)
                bond = next(b for b in candidate.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
                bond.SetStereo(Chem.BondStereo.STEREOANY)
                self.assertEqual(_stereo(original) == _enumerator_stereo(original, candidate), equal)
                self.assertEqual(bond.GetStereo(), Chem.BondStereo.STEREOANY)

        carbonyl = Chem.MolFromSmiles("CC=O")
        marked = Chem.Mol(carbonyl)
        marked.GetBondWithIdx(1).SetStereo(Chem.BondStereo.STEREOANY)
        self.assertNotEqual(_stereo(marked), _enumerator_stereo(marked, carbonyl))

    def test_caps_and_leftover_h_warning(self):
        for options, field in ((["--max-variants", "1"], "truncated"),
                               (["--ring-max-tautomers", "1"], "incomplete")):
            output = self.path / field
            command = _run(self.path, ROOT, output,
                           ["--smiles", SMILES, "--method", "ring", *options])
            report = json.loads((output / "summary.json").read_text())
            detail = report["ring"]["parents"]["1"]
            self.assertTrue(detail[field])
            self.assertIn("Ring provider", command.stdout)
            self.assertEqual(len(_rows(output / "states.tsv")), 1)
        path = cli.write_ccd(_embedded(), self.path, 7)
        parent = cli.heavy(cli.read_ccd(path)[0])
        details = {}
        result, _, errors = cli.enumerate_parent(
            parent, 1, self.path, 7., 8, {"ring": (enumerate_ring, 128)},
            ring_issue="Stereo-preserving H removal left explicit H; no ring alternatives",
            ring_diagnostics=details, original_ring_ccd=path)
        self.assertEqual(len(result), 1)
        self.assertFalse(errors)
        self.assertIn("left explicit H", details["warnings"][0])

    def test_existing_provider_output_bytes(self):
        # A checkout of the prior release is optional. On a clean checkout
        # compare two executions and check the provider and molecular identity.
        baseline = Path(LEGACY_ROOT).resolve() if LEGACY_ROOT else ROOT
        self.assertTrue((baseline / "fixed_dock/ligand_states.py").is_file())
        methods = [["obabel"]] if shutil.which("obabel") else []
        if importlib.util.find_spec("dimorphite_dl") is not None:
            methods.append(["dimorphite"])
            if methods[0] == ["obabel"]:
                methods.append(["obabel", "dimorphite"])
        if not methods:
            self.skipTest("Install Open Babel or Dimorphite-DL to check other providers.")
        for i, method in enumerate(methods):
            before, after = self.path / f"old-{i}", self.path / f"new-{i}"
            args = ["--smiles", "CCN", "--method", *method]
            _run(self.path, baseline, before, args)
            _run(self.path, ROOT, after, args)
            rows = _rows(after / "states.tsv")
            self.assertTrue(rows)
            self.assertIn("input", rows[0]["methods"].split(","))
            self.assertEqual(rows[0]["smiles"], "CCN")
            self.assertTrue(set(method).issubset({name for row in rows for name in row["methods"].split(",")}))
            self.assertEqual(sorted(p.name for p in before.iterdir()), sorted(p.name for p in after.iterdir()))
            for path in before.iterdir():
                current = after / path.name
                if LEGACY_ROOT and path.name == "parents.tsv":
                    # The release adds two representation audit columns.
                    old_rows, new_rows = _rows(path), _rows(current)
                    self.assertEqual(len(old_rows), len(new_rows))
                    for old, new in zip(old_rows, new_rows, strict=True):
                        self.assertEqual(old, {k: new[k] for k in old})
                        expected = "equal" if "dimorphite" in method else ""
                        self.assertEqual(new["dimorphite_provider"], expected)
                        self.assertEqual(new["dimorphite_conversion"], expected)
                elif LEGACY_ROOT and path.name == "summary.json":
                    old, new = json.loads(path.read_text()), json.loads(current.read_text())
                    self.assertEqual(old, {k: new[k] for k in old})
                    self.assertEqual(new["recovered_dimorphite_labels"], {})
                else:
                    self.assertEqual(path.read_bytes(), current.read_bytes())


if __name__ == "__main__":
    unittest.main()
