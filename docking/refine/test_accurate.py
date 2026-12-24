"""Regression checks for the default Trim profile's routing and pose trace."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import accurate
from .prediction import Refined

ROOT = Path(__file__).resolve().parents[2]


class AccurateProfileTests(unittest.TestCase):
    def test_promotion_preserves_pose_metadata_and_full_order(self):
        indices = np.array([3, 7, 2])
        xyz = np.arange(27).reshape(3, 3, 3).astype(float)
        ranked = Refined(indices, xyz, xyz + .1, np.array([-3., -5., -2.]),
                         dict(order=[3, 7, 2, 6], selected=indices.tolist(),
                              atom_adjustment=[1., 2., 3.], step_factor=[.1, .2, .3],
                              displacement_A=[.4, .5, .6]))
        for modes, expected in ((1, [1]), (3, [1, 0, 2])):
            result = accurate.promote(ranked, 1, modes)
            np.testing.assert_array_equal(result.indices, indices[expected])
            np.testing.assert_array_equal(result.xyz, ranked.xyz[expected])
            np.testing.assert_array_equal(result.input_xyz, xyz[expected])
            np.testing.assert_array_equal(result.input_energy, ranked.input_energy[expected])
            self.assertEqual(result.diagnostics["order"], [7, 3, 2, 6])
            self.assertEqual(result.diagnostics["ensemble_shortlist"], [3, 7, 2])
            self.assertEqual(result.diagnostics["ensemble_original_rank"], 2)
            self.assertEqual(result.diagnostics["atom_adjustment"], np.array([1., 2., 3.])[expected].tolist())
            self.assertEqual(result.diagnostics["step_factor"], np.array([.1, .2, .3])[expected].tolist())
            self.assertEqual(result.diagnostics["displacement_A"], np.array([.4, .5, .6])[expected].tolist())

    def test_conditioning_timeout_uses_original_query(self):
        ligand = ROOT / "benchmarks/components/STI.cif"
        prior = SimpleNamespace(points=np.zeros((3, 3)), elements=np.array([6, 7, 8]))
        search = Mock(return_value="archive")
        with TemporaryDirectory() as tmp, patch.object(accurate, "condition_query", return_value=None) as condition:
            result, receipt = accurate.search_site(ligand, search, prior, Path(tmp))
        self.assertEqual(result, "archive")
        search.assert_called_once_with(ligand)
        self.assertTrue(receipt["weft_eligible"])
        self.assertFalse(receipt["weft_conditioned"])
        self.assertEqual(receipt["conditioning_fallback"]["reason"], "timeout")
        self.assertEqual(condition.call_args.args[-1], 60.)

    def test_conditioning_success_even_without_additional_frames(self):
        ligand = ROOT / "benchmarks/components/STI.cif"
        prior = SimpleNamespace(points=np.zeros((3, 3)), elements=np.array([6, 7, 8]))
        search = Mock(return_value="archive")

        def condition(method, original, destination, *args):
            shutil.copyfile(original, destination)
            return dict(selected=[])

        with TemporaryDirectory() as tmp, patch.object(accurate, "condition_query", side_effect=condition):
            destination = Path(tmp) / "conditioned"
            _, receipt = accurate.search_site(ligand, search, prior, destination)
            search.assert_called_once_with(destination / ligand.name)
            self.assertTrue(receipt["weft_eligible"] and receipt["weft_conditioned"])
            self.assertEqual(receipt["weft_generation"]["conformers"], 0)
            self.assertEqual(receipt["conditioned_ligand_sha256"], accurate.digest(ligand))

    def test_lower_flexibility_does_not_condition_query(self):
        ligand = ROOT / "benchmarks/components/BEN.cif"
        search = Mock(return_value="archive")
        with TemporaryDirectory() as tmp, patch.object(accurate, "condition_query") as condition:
            _, receipt = accurate.search_site(ligand, search, None, Path(tmp))
        search.assert_called_once_with(ligand)
        condition.assert_not_called()
        self.assertFalse(receipt["weft_eligible"] or receipt["weft_conditioned"])
