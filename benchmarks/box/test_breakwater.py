"""Receptor-side comparisons should depend only on the shared geometry."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from docking.refine import breakwater as B
from docking.refine.choice._environment import AtomEnvironment
from .breakwater_data import footprint

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = AtomEnvironment.from_files(ROOT / "structures/3PTB.cif", ROOT / "components/BEN.cif")

    def test_coordinates_are_relative_and_labels_do_not_change_features(self):
        env = self.env
        rec = env.receptor
        rng = np.random.default_rng(61)
        center = rec.xyz.mean(0)
        xyz = center + rng.normal(size=(8, len(env.atom_names), 3)) * 4
        first = B.contacts(env, xyz, center)
        self.assertEqual(first.static.shape, (40, 33))
        self.assertEqual(first.values.shape, (8, 40, 39))
        self.assertGreater(first.values[:, :, 0].max(), 0.5)
        self.assertTrue(np.isfinite(first.values).all())
        rotation = Rotation.random(random_state=rng).as_matrix()
        bias = np.array([97.0, 6.0, -12.0])
        new = rec.xyz @ rotation + bias
        moved = replace(
            rec,
            xyz=new,
            tree=cKDTree(new),
            axes=rec.axes @ rotation,
            normal=rec.normal @ rotation,
            hydrogen=rec.hydrogen @ rotation,
        )
        alternate = B.contacts(
            AtomEnvironment(moved, env.ligand), xyz[::-1] @ rotation + bias, center @ rotation + bias
        )
        np.testing.assert_array_equal(first.residue, alternate.residue)
        np.testing.assert_allclose(first.static, alternate.static, atol=0.003)
        np.testing.assert_allclose(first.values, alternate.values[::-1], atol=0.003)
        expected = first.values.copy()
        labels = footprint(rec, env.ligand, first.residue, xyz[0])
        np.testing.assert_allclose(labels[:, 0], first.values[0, :, 0], atol=0.001)
        empty = footprint(rec, env.ligand, first.residue, xyz[0] + 1000.0)
        self.assertTrue(np.all(empty == 0.0))
        np.testing.assert_array_equal(expected, first.values)

    def test_empty_contacts_are_finite_and_decoys_have_ordered_atoms(self):
        env = self.env
        center = np.array([10000.0, 2000.0, 3000.0])
        xyz = center + np.random.default_rng(77).normal(size=(3, len(env.atom_names), 3))
        item = B.contacts(env, xyz, center)
        np.testing.assert_array_equal(item.values[:, :, :12], 0.0)
        self.assertTrue(np.isfinite(item.values).all())
        with self.assertRaises(ValueError):
            B.interface(
                ROOT / "structures/3PTB.cif", ROOT / "components/BEN.cif", env.atom_names[::-1], xyz, center
            )

    @unittest.skipUnless(find_spec("torch"), "training environment only")
    def test_weights_match_training_and_ignore_padding_and_order(self):
        from .fit_breakwater import Case, Breakwater, batch, export
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(13)
        rng = np.random.default_rng(123)

        def uniform(*shape):
            return rng.random(shape).astype(np.float16)

        examples = [
            Case(
                "train",
                "s",
                False,
                uniform(n, 33),
                uniform(24, n, 39),
                uniform(24, 585),
                uniform(n, 6),
                uniform(24).astype(np.float32),
            )
            for n in (33, 40)
        ]
        model = Breakwater(examples, dim=24).eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            digest = export(model, examples[0], path)
            with self.assertRaises(ValueError):
                B.load(str(path), "f" * 64)
            w = B.load(str(path), digest)
            inputs, target, label = batch(examples)
            with torch.inference_mode():
                checked = model(*inputs)[0].numpy()
            for expected, e in zip(checked, examples, strict=True):
                predicted = B.predict(w, e.static[::-1], e.local[::-1, ::-1], e.features[::-1])
                np.testing.assert_allclose(expected, predicted[::-1], atol=1.0e-5)
