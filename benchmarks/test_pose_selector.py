import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from pose_selector import GEOMETRY_FEATURES, Selector, geometry_features, rank_poses, scored_poses


class SelectorTests(unittest.TestCase):
    def test_model_uses_frozen_scale_and_feature_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "selector.json"
            parameters = {"features": ["a", "b"], "scale": [2, 4], "scaled_coefficients": [1, -2]}
            path.write_text(json.dumps(parameters))
            model = Selector.load(path)
            np.testing.assert_allclose(model.scores(["a", "b"], np.array([[8, 4], [2, 4]])), [2, -1])
            with self.assertRaisesRegex(ValueError, "names or order"):
                model.scores(["b", "a"], np.array([[8, 4]]))
            parameters["scale"][0] = 0
            path.write_text(json.dumps(parameters))
            with self.assertRaisesRegex(ValueError, "positive finite scales"):
                Selector.load(path)

    def test_geometry_uses_fixed_cutoffs_and_clipped_peer_distance(self):
        xyz = np.array([[[0., 0., 0.]], [[10., 0., 0.]]])
        receptor = [(2., 0., 0.)]
        geometry = geometry_features(xyz, receptor, receptor, [0])
        np.testing.assert_allclose(geometry, [[1, 1, 1, 2, 1, 5], [0, 0, 0, 7, 0, 5]])
        single = geometry_features(xyz[:1], receptor, [], [])
        np.testing.assert_allclose(single, [[1, 1, 1, 2, 0, 0]])

    def test_scored_poses_rejects_mismatched_model_ids(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "poses.cif"
            path.write_text("data_test\nloop_\n_fixed_dock_pose.model_id\n_fixed_dock_pose.score\n"
                            "1 -3\n2 -2\nloop_\n_atom_site.pdbx_PDB_model_num\n1\n3\n")
            with self.assertRaisesRegex(ValueError, "one native score per positive model ID"):
                scored_poses(path, None)

    def test_ranking_normalizes_native_values_and_breaks_ties_by_native_rank(self):
        features = ("native_gap_AU_per_atom", *GEOMETRY_FEATURES, "steric")
        weights = np.zeros(len(features))
        weights[[0, -1]] = [1, 1]
        selector = Selector(features, np.ones(len(features)), weights, None)
        coordinates = np.zeros((3, 2, 3))
        with (patch("pose_selector.read_ccd", return_value=(Chem.MolFromSmiles("CO"), {})),
              patch("pose_selector.scored_poses", return_value=([1, 3, 7], np.array([-5, -4, -3]), coordinates)),
              patch("pose_selector.receptor_points", return_value=([(2., 0., 0.)], [])),
              patch("pose_selector.native_terms", return_value=(["steric"], np.array([[0], [3], [2]])))):
            ranked = rank_poses(selector, Path("receptor.cif"), Path("ligand.cif"), Path("poses.cif"), Path("terms"))
        self.assertEqual([r["model_id"] for r in ranked], [3, 7, 1])
        self.assertEqual([r["native_rank"] for r in ranked], [2, 3, 1])
        self.assertEqual([r["selector_score"] for r in ranked], [2, 2, 0])


if __name__ == "__main__":
    unittest.main()
