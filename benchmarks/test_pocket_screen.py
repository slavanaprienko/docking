"""Check scaffold-held predictions and native-energy backoff."""

import unittest

import numpy as np
from rdkit import Chem

if __package__:
    from .pocket_screen import fit_screen, held_out_scores, scaffold_groups
else:
    from pocket_screen import fit_screen, held_out_scores, scaffold_groups


class PocketScreenTests(unittest.TestCase):
    def test_native_signal_and_missing_energy_backoff(self):
        smiles = ["c1ccccc1", "c1ccccc1", "C1CCCCC1", "C1CCCCC1"]
        labels = [1, 0, 1, 0]
        energy = [-9., -3., -10., -2.]
        model = fit_screen(smiles, labels, energy)
        query = ["c1ccccc1"] * 3
        ligand, hybrid = model.predict(query, [-10., -2., np.nan])
        np.testing.assert_array_equal(ligand, [ligand[0]] * 3)
        self.assertGreater(hybrid[0], hybrid[1])
        self.assertEqual(hybrid[2], ligand[2])
        model_without_energy = fit_screen(smiles, labels, [None] * len(smiles))
        no_energy_ligand, no_energy_hybrid = model_without_energy.predict(query, [-10., -2., None])
        np.testing.assert_array_equal(ligand, no_energy_ligand)
        np.testing.assert_array_equal(no_energy_ligand, no_energy_hybrid)

    def test_test_fold_labels_and_native_values_do_not_fit_held_model(self):
        smiles = ["c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "N1CCCCC1", "c1ccncc1",
                  "O1CCCCC1", "c1ncc[nH]1", "CCC", "CCCO"]
        labels = np.array([1, 0, 0, 1, 0, 1, 0, 0, 1])
        energy = np.linspace(-10., -2., len(smiles))
        folds, first_ligand, first_hybrid, _ = held_out_scores(smiles, labels, energy)
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(folds[-2], folds[-1])
        held = folds == folds[0]
        changed = labels.copy()
        changed[held] = 1 - changed[held]
        second_folds, second_ligand, second_hybrid, _ = held_out_scores(smiles, changed, energy)
        np.testing.assert_array_equal(folds, second_folds)
        np.testing.assert_allclose(first_ligand[held], second_ligand[held])
        np.testing.assert_allclose(first_hybrid[held], second_hybrid[held])

        energy[0] = 1000.
        third_folds, third_ligand, third_hybrid, _ = held_out_scores(smiles, labels, energy)
        np.testing.assert_array_equal(folds, third_folds)
        np.testing.assert_allclose(first_ligand, third_ligand)
        self.assertEqual(third_hybrid[1], first_hybrid[1])

    def test_scaffold_groups_join_tautomers_with_identical_connectivity(self):
        mols = [Chem.MolFromSmiles(smiles) for smiles in ("O=c1cccc[nH]1", "Oc1ccccn1", "c1ccccc1")]
        groups = scaffold_groups(mols)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_zero_positive_training_has_finite_shared_fallback(self):
        model = fit_screen(["c1ccccc1", "C1CCCCC1"], [0, 0], [-6., -3.])
        ligand, hybrid = model.predict(["c1ccccc1", "C1CCCCC1"], [None, -9.])
        np.testing.assert_array_equal(ligand, hybrid)
        self.assertLess(ligand[0], 0.)
        self.assertEqual(ligand[0], ligand[1])

    def test_reject_shape_mismatch_and_nonbinary_measurements(self):
        with self.assertRaisesRegex(ValueError, "one binary measured label"):
            fit_screen(["c1ccccc1"], [2], [-6.])
        with self.assertRaisesRegex(ValueError, "one finite native energy"):
            fit_screen(["c1ccccc1"], [1], [-6., -3.])


if __name__ == "__main__":
    unittest.main()
