"""Training partition, matching and portable inference checks on synthetic data."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from docking.refine import box, fulmar, gannet, osprey, sounder, tern
from .augment import align, paired
from .graph_data import Example, batches, matched_errors
from .plan import plan
from .report import read, registration


class Provenance(unittest.TestCase):
    def test_only_train_structures_survive_the_blocklist(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, accession in [("1AAA", "P1"), ("1BBB", "P1-3"), ("1CCC", "P2"), ("1DDD", "P3")]:
                d = root / f"{key}_ABC"
                d.mkdir()
                (d / "preparation.json").write_text(json.dumps(dict(entry=key, accession=accession)))
            rows = plan(root, ["1AAA_ABC__1BBB_ABC", "1AAA_ABC__1CCC_ABC"], {"1CCC"})
            self.assertEqual(len(rows), 4)
            self.assertFalse(any("1CCC" in r["pair"] for r in rows))
            self.assertEqual(len({r["split"] for r in rows if r["family"] == "P1"}), 1)
            with self.assertRaises(ValueError):
                plan(root, ["1AAA_ABC__1DDD_ABC"], {"1CCC"})

    def test_physical_endpoint_is_joint_and_inclusive(self):
        self.assertEqual(len(registration()), 2772)
        row = dict(pose="a" * 64, checks="1" * 20, rmsd="2.0", hit="1", near="1", error="")
        self.assertTrue(read(row).hit)
        with self.assertRaises(ValueError):
            read(dict(row, rmsd="2.000001"))
        with self.assertRaises(ValueError):
            read(dict(row, checks="0" + "1" * 19))
        self.assertFalse(read(dict(row, hit="0", checks="0" + "1" * 19)).hit)
        self.assertTrue(read(dict(row, hit="0", near="0", rmsd="", error="inference", pose="")).failed)

    def test_generated_placements_share_shapes_and_keep_chirality(self):
        rng = np.random.default_rng(23)
        y = rng.normal(size=(10, 3))
        p = np.array([np.arange(len(y)), np.arange(len(y))[::-1]])
        x = y[::-1] @ Rotation.random(24, random_state=rng).as_matrix() + rng.normal(size=(24, 1, 3))
        result, distance = align(x, y, p)
        np.testing.assert_allclose(distance, 0.0, atol=1.0e-10)
        np.testing.assert_allclose(matched_errors(result, y, p), 0.0, atol=1.0e-7)
        shapes = paired(x, y, p, rng)
        d = np.linalg.norm(shapes[:, :, None] - shapes[:, None], axis=-1)
        np.testing.assert_allclose(d[:5], d[5:], atol=1.0e-8)
        oriented = np.linalg.det(shapes[:, 1:4] - shapes[:, :1])
        self.assertTrue(np.all(np.sign(oriented) == np.sign(oriented[0])))

    def test_matching_uses_one_automorphism_for_the_whole_pose(self):
        points = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        reference = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        error = matched_errors(points, reference, np.array([[0, 1], [1, 0]]))
        self.assertEqual(error.sum(), 3.0)


@unittest.skipUnless(find_spec("torch"), "Training checks need the CPU training environment")
class Portable(unittest.TestCase):
    def test_networks_match_training_runtime_and_ignore_pose_order(self):
        import torch
        from .fit_gannet import Network
        from .osprey import Osprey
        from .fulmar import Fulmar
        from .tern import Tern

        rng = np.random.default_rng(331)
        torch.manual_seed(17)
        n = 10
        with TemporaryDirectory() as tmp:
            for cls, runtime in ((Network, gannet), (Osprey, osprey), (Fulmar, fulmar), (Tern, tern)):
                with self.subTest(model=runtime.VERSION):
                    examples = []
                    for atoms in (6, 11):
                        a = rng.normal(size=(n, atoms, 160)).astype(np.float32)
                        a[:, :, :25] = a[0, :, :25]
                        p = rng.normal(size=(n, 585)).astype(np.float32)
                        edge = np.array([(k, k + 1) for k in range(atoms - 1)], np.int32)
                        xyz = rng.normal(size=(n, atoms, 3)).astype(np.float32)
                        examples.append(
                            Example(
                                "group",
                                "pair",
                                False,
                                a,
                                edge,
                                p,
                                np.zeros(n),
                                np.zeros((n, atoms)),
                                xyz if cls in (Osprey, Tern) else None,
                            )
                        )
                    m = cls(examples, atom_dim=12, pose_dim=32).eval()
                    _, inputs, _ = next(batches(examples, n, 2))
                    with torch.no_grad():
                        output = m(*map(torch.from_numpy, inputs))
                        expected = output[0].numpy()
                    file = Path(tmp) / (runtime.VERSION + ".npz")
                    weights = {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}
                    np.savez_compressed(file, version=runtime.VERSION, schema=sounder.schema(), **weights)
                    with self.assertRaises(ValueError):
                        box.network(file, "0" * 64)
                    portable = box.network(file, sha256(file.read_bytes()).hexdigest())
                    for i, example in enumerate(examples):
                        for order in (np.arange(n), rng.permutation(n)):
                            xyz = (
                                example.xyz
                                if example.xyz is not None
                                else np.zeros((*example.error.shape, 3))
                            )
                            actual = portable.predict(
                                example.atom[order],
                                example.edge,
                                example.pose[order],
                                xyz[order][:, :, (2, 0, 1)] + 5.0,
                            )
                            np.testing.assert_allclose(actual, expected[i, order], atol=1.0e-5, rtol=1.0e-5)
                            if cls is Tern:
                                _, _, moved = portable.predict(
                                    example.atom[order],
                                    example.edge,
                                    example.pose[order],
                                    xyz[order][:, :, (2, 0, 1)] + 5.0,
                                    explain=True,
                                )
                                torch_field = output[2].numpy()[i, order, : xyz.shape[1]]
                                np.testing.assert_allclose(
                                    moved, torch_field[:, :, (2, 0, 1)], atol=1.0e-5, rtol=1.0e-5
                                )
