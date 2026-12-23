"""Smoke checks for combining distant site scaffold correspondences."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import write_ccd
from docking.refine import loom


class LoomTests(unittest.TestCase):
    def test_joint_map_checks_assignment_and_distance_bounds(self):
        topological = np.full((6, 6), 5.)
        lower = np.zeros((6, 6))
        upper = np.full((6, 6), 10.)
        points = np.column_stack([np.arange(6), np.zeros(6), np.zeros(6)])
        first, second = {i: i for i in range(3)}, {i: i for i in range(3, 6)}
        joined = loom.joint_mapping(first, second, topological, lower, upper, points)
        self.assertEqual(joined[0], first | second)
        self.assertIsNone(loom.joint_mapping(first, second | {0: 4}, topological, lower, upper, points))
        self.assertIsNone(loom.joint_mapping(first, {3: 0, 4: 4, 5: 5}, topological, lower, upper, points))
        upper[:] = 2
        self.assertIsNone(loom.joint_mapping(first, second, topological, lower, upper, points))

    def test_two_remote_fragments_condition_complete_frames(self):
        graph = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1OCCCCCCOc2ncccc2"))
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
            destination = directory / "loom.cif"
            receipt = loom.add_conformers(ligand, destination, points, elements)
            self.assertGreater(receipt["loom"]["joint_mappings"], 0)
            self.assertLessEqual(receipt["attempted_mappings"], 6)
            selected = [row for row in receipt["selected"] if row["constraint_kind"] == "joint"]
            self.assertTrue(selected)
            self.assertGreater(max(row["mapped_atoms"] for row in selected), 12)
            self.assertLess(min(row["target_rmsd_A"] for row in selected), .5)
            block = gemmi.cif.read_file(str(destination)).sole_block()
            rows = block.find("_docking_conformer.", ("id", "atom_id", "x", "y", "z"))
            self.assertEqual(len(rows), len(receipt["selected"]) * graph.GetNumAtoms())


if __name__ == "__main__":
    unittest.main()
