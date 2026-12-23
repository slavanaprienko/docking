"""Smoke checks for Weft's constrained query conformer frames."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import _preserves_stereo, write_ccd
from benchmarks.run import read_ccd_block, place
from docking.refine import weft


class WeftTests(unittest.TestCase):
    def test_proper_alignment(self):
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
        mirrored = xyz * [-1., 1., 1.]
        fitted = weft.aligned(xyz, np.arange(4), mirrored)
        self.assertGreater(np.linalg.det(fitted[1:] - fitted[0]), 0)
        self.assertGreater(weft.rmsd(fitted, mirrored), .1)

    def test_complete_stereochemical_frames_and_fallback(self):
        graph = Chem.AddHs(Chem.MolFromSmiles("CCCOc1ccc(CC[C@H](C)CC(=O)NCC)cc1"))
        independent, marker = Chem.Mol(graph), Chem.Mol(graph)
        for molecule, seed in ((independent, 17), (marker, 79)):
            self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=seed), 0)
            AllChem.MMFFOptimizeMolecule(molecule, maxIters=160)
        heavy = [atom.GetIdx() for atom in marker.GetAtoms() if atom.GetAtomicNum() > 1]
        points = marker.GetConformer().GetPositions()[heavy] + [7., 12., 5.]
        elements = np.array([marker.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            ligand = write_ccd(independent, directory, 1)
            original_bytes = ligand.read_bytes()
            target = directory / "conditioned.cif"
            receipt = weft.add_conformers(ligand, target, points, elements)
            self.assertEqual(ligand.read_bytes(), original_bytes)
            self.assertGreater(len(receipt["selected"]), 0)
            self.assertLessEqual(len(receipt["selected"]), 4)
            self.assertTrue(all(row["target_rmsd_A"] <= 1. for row in receipt["selected"]))
            block = gemmi.cif.read_file(str(target)).sole_block()
            original = read_ccd_block(block)[0]
            names = [a.GetProp("ccd_name") for a in original.GetAtoms()]
            frames = {}
            for frame, name, *coords in block.find("_docking_conformer.", ("id", "atom_id", "x", "y", "z")):
                frames.setdefault(int(frame), {})[gemmi.cif.as_string(name)] = list(map(float, coords))
            self.assertEqual(len(frames), len(receipt["selected"]))
            for frame in frames.values():
                self.assertEqual(set(frame), set(names))
                self.assertTrue(_preserves_stereo(place(original, [frame[name] for name in names])))
            fallback = directory / "fallback.cif"
            with patch.object(weft.grapnel, "mappings", return_value=[]):
                empty = weft.add_conformers(ligand, fallback, points, elements)
            self.assertEqual(empty["selected"], [])
            self.assertEqual(fallback.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
