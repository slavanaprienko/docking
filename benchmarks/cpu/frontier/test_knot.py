"""Synthetic geometry and feature-schema checks for interaction networks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from benchmarks.ligand_preparation import write_ccd
from docking.refine import knot, weft_rank
from docking.refine.choice._environment import AtomEnvironment
from docking.refine.choice._site_inputs import Ligand, Receptor


class KnotTests(unittest.TestCase):
    def test_matching_capacity_not_greedy(self):
        atom = np.array([0, 0, 1])
        receptor = np.array([0, 1, 0])
        quality = np.array([.9, .8, .8])
        chosen = knot.matches(atom, receptor, quality)
        self.assertEqual(set(chosen), {1, 2})
        self.assertAlmostEqual(quality[chosen].sum(), 1.6)

    def test_network_rigid_invariance(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("NCCOc1ccccc1"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=17), 0)
        AllChem.MMFFOptimizeMolecule(molecule)
        points = molecule.GetConformer().GetPositions()[:molecule.GetNumHeavyAtoms()]
        with TemporaryDirectory() as tmp:
            path = write_ccd(molecule, Path(tmp), 1)
            ligand = Ligand.from_ccd(path)
            receptor_groups = {
                ("A", "1", "", "ASP"): [("", 1., "OD1", "O", points[0] + [2.9, 0., 0.]),
                                        ("", 1., "CG", "C", points[0] + [4.2, 0., 0.])],
                ("A", "2", "", "LYS"): [("", 1., "NZ", "N", points[3] + [0., 3., 0.]),
                                        ("", 1., "CE", "C", points[3] + [0., 4.4, 0.])],
            }
            def groups(rotation, translation):
                return {key: [(alt, occupancy, name, element, rotation.apply(xyz) + translation)
                              for alt, occupancy, name, element, xyz in records]
                        for key, records in receptor_groups.items()}
            identity = Rotation.identity()
            original = knot.Network(AtomEnvironment(Receptor.from_groups(groups(identity, np.zeros(3))), ligand))
            moved = Rotation.from_rotvec([.5, -.7, .3])
            translation = np.array([12., 21., -8.])
            transformed = knot.Network(AtomEnvironment(Receptor.from_groups(groups(moved, translation)), ligand))
            first = original.transform(points[None])
            second = transformed.transform((moved.apply(points) + translation)[None])
            np.testing.assert_allclose(first, second, atol=1.e-6)
            far = original.transform((points + 1000.)[None])
            np.testing.assert_allclose(far[0, :-10], 0., atol=1.e-6)
            np.testing.assert_allclose(far[0, -10:], first[0, -10:], atol=1.e-6)

    def test_incumbent_relative_pool(self):
        pool = weft_rank.PairPool(np.zeros((3, len(weft_rank.FEATURE_NAMES)), np.float32),
                                  np.zeros((3, 2, 3), np.float32), np.zeros(3), np.arange(3),
                                  np.arange(3), 1, 2)
        values = np.arange(3 * len(knot.FEATURE_NAMES), dtype=np.float32).reshape(3, -1)
        extended = knot.augmented_pool(pool, values)
        self.assertEqual(extended.values.shape[1], len(knot.paired_feature_names()))
        np.testing.assert_array_equal(extended.values[:, -len(knot.FEATURE_NAMES):], values - values[1])
        np.testing.assert_array_equal(extended.xyz, pool.xyz)


if __name__ == "__main__":
    unittest.main()
