"""Regression checks for the benchmark-compatible site score and file interface."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from . import mooring, mooring_cli
from .dock import Docked
from fixed_dock.inputs import Record, prepare_record
from fixed_dock.site import cocrystal_coordinates, site_coordinates


ROOT = Path(__file__).resolve().parents[2]
RECEPTOR = ROOT / "benchmarks/structures/3PTB.cif"


class MooringTest(unittest.TestCase):
    def test_overlap(self):
        site = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        protein = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [20.0, 0.0, 0.0]])
        poses = np.array([site, site + 20.0])
        scores = mooring.overlap(poses, site, protein)
        self.assertEqual(scores[0], 1.0)
        self.assertLess(scores[1], 1e-6)
        translated = mooring.overlap(poses + 7, site + 7, protein + 7)
        np.testing.assert_allclose(scores, translated)

    def test_site_file_and_independent_cocrystal(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=17), 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "site.sdf"
            with Chem.SDWriter(str(path)) as writer:
                writer.write(mol)
            np.testing.assert_allclose(
                site_coordinates(path, heavy_only=False),
                mol.GetConformer().GetPositions(),
                atol=0.0001,
            )
        self.assertGreater(len(cocrystal_coordinates(RECEPTOR, "C")), 2)

    def test_frozen_search_and_cli_scores(self):
        site = cocrystal_coordinates(RECEPTOR, "C")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            ccd, _ = prepare_record(Record("query", "CCO"), folder, 1, False)
            engine = mooring.Mooring(RECEPTOR, site, chain="A", device="cpu")
            direct = np.array([1.0, 2.0])
            prior = np.array([0.9, 0.1])
            poses = np.zeros((2, 3, 3))
            energy = np.array([-4.0, -5.0])
            raw = Docked(poses, energy, direct, np.array([1, 0]))
            with (
                patch.object(mooring, "dock", return_value=raw) as search,
                patch.object(mooring, "overlap", return_value=prior),
            ):
                mol, result = engine.predict(ccd)
            call = search.call_args
            np.testing.assert_allclose(call.args[3], site.mean(0))
            self.assertEqual(
                {k: v for k, v in call.kwargs.items() if k != "shapes"},
                dict(
                    device="cpu",
                    starts=1024,
                    steps=80,
                    keep=40,
                    radius=10.0,
                    seed=17,
                    repair=True,
                    placement_trials=8,
                ),
            )
            self.assertEqual(call.kwargs["shapes"].shape[1:], (3, 3))
            np.testing.assert_allclose(result.scores, [1.4, -1.4])
            np.testing.assert_array_equal(result.order, [0, 1])
            out = folder / "out"
            with patch.object(mooring.Mooring, "predict", return_value=(mol, result)):
                status = mooring_cli.main(
                    [
                        "--receptor",
                        str(RECEPTOR),
                        "--chain",
                        "A",
                        "--cocrystal-instance",
                        "C",
                        "--smiles",
                        "CCO",
                        "--out-dir",
                        str(out),
                        "--device",
                        "torch-cpu",
                    ]
                )
            self.assertEqual(status, 0)
            with (out / "scores.tsv").open() as stream:
                (row,) = csv.DictReader(stream, delimiter="\t")
            self.assertAlmostEqual(float(row["score"]), 1.4)
            ranked = list(Chem.SDMolSupplier(str(out / row["pose_file"])))
            self.assertEqual(ranked[0].GetIntProp("rank"), 1)
            self.assertAlmostEqual(ranked[0].GetDoubleProp("pose_score"), 1.4)
            self.assertAlmostEqual(ranked[0].GetDoubleProp("site_overlap"), 0.9)
            self.assertEqual(json.loads((out / "run.json").read_text())["starts"], 1024)

    def test_lodestar_shared_scaffold(self):
        from .lodestar import rerank

        points, elements = cocrystal_coordinates(RECEPTOR, "C", with_elements=True)
        self.assertEqual(sorted(elements), [6] * 7 + [7] * 2)
        mol = Chem.MolFromSmiles("CCCCCCCC")
        xyz = np.array([[i * 1.5, 0., 0.] for i in range(8)])
        poses = np.stack([xyz + 10., xyz])
        old = np.array([0.2, 0.1])
        updated = rerank(mol, poses, old, xyz, [6] * 8)
        self.assertGreater(updated[1], updated[0])
        np.testing.assert_array_equal(rerank(mol, poses, old, xyz[:5], [6] * 5), old)
