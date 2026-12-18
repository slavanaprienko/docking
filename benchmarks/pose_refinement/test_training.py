"""Synthetic contract and sampling tests for the optional training recipe."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from rdkit import Chem

from . import choice_fit, inputs, rigid_rows, sampling


def _manifest(root):
    rows = []
    for i in range(5):
        entry = f"{i + 1}AAA"
        component = f"C{i}"
        rows.append({"entry": entry, "component": component, "directory": f"{entry}_{component}",
                     "component_id": f"group-{i}", "graph": f"graph-{i}", "fold": i,
                     "train_folds": [j for j in range(5) if j != i], "heavy_atoms": 2,
                     "structure_sha256": "a" * 64, "ccd_sha256": "b" * 64})
    manifest = root / "development.json"
    inputs.save(manifest, {"items": rows})
    return manifest, rows


class InputsTests(unittest.TestCase):
    def test_fold_excludes_overlap_and_rejects_test_case_requests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, rows = _manifest(root)
            expected = inputs.fold_rows(manifest, 0)
            self.assertEqual(expected, rows[1:])
            with self.assertRaisesRegex(ValueError, "training members"):
                inputs.fold_rows(manifest, 0, [rows[0]["directory"]])
            rows[1]["graph"] = rows[0]["graph"]
            manifest.unlink()
            inputs.save(manifest, {"items": rows})
            with self.assertRaisesRegex(ValueError, "held-out graph"):
                inputs.fold_rows(manifest, 0)

    def test_case_digest_and_training_label_boundaries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, rows = _manifest(root)
            row = rows[1]
            key = row["directory"]
            folder = root / key
            folder.mkdir()
            for name in ("receptor.cif", "ligand.cif"):
                (folder / name).write_text("synthetic", encoding="utf-8")
            poses = np.zeros((32, 2, 3), dtype=np.float32)
            np.savez(folder / "poses.npz", poses_A=poses, ccd_names=["C1", "C2"],
                     native_energy=np.arange(32, dtype=np.float32), baseline_indices=np.arange(24))
            np.savez(folder / "coordinates.npz", ccd_names=["C1", "C2"],
                     references_A=poses[:1].astype(float), primary_reference=np.asarray(0))
            digest = inputs.digest(manifest)
            inputs.save(folder / "receipt.json", inputs.case_receipt(folder, row, digest))
            case = inputs.load_case(root, row, digest)
            self.assertEqual(case.names, ("C1", "C2"))
            label_dir = root / "labels"
            (label_dir / key).mkdir(parents=True)
            path = label_dir / key / "labels.npz"
            np.savez(path, rmsd_A=np.ones(32, dtype=np.float64))
            note = {"identity": inputs.label_identity(case), "sha256": inputs.digest(path), "rdkit": "test"}
            inputs.save(path.with_name("receipt.json"), note)
            rmsd, _ = inputs.load_labels(case, label_dir)
            self.assertEqual(len(rmsd), 32)
            np.savez(path, rmsd_A=np.zeros(32, dtype=np.float64))
            with self.assertRaisesRegex(ValueError, "cache does not match"):
                inputs.load_labels(case, label_dir)
            with (folder / "ligand.cif").open("a", encoding="utf-8") as stream:
                stream.write("modified")
            with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
                inputs.load_case(root, row, digest)


class SamplingTests(unittest.TestCase):
    def test_choice_sites_and_derangement(self):
        molecule = Chem.MolFromSmiles("CO")
        reference = np.array([[0., 0., 0.], [0., 1., 0.]])
        shift = np.array([0., .4, .8, 1.5, 1.501, 2.499, 2.5, 2.6, 3.5, 5.])
        poses = np.broadcast_to(reference, (len(shift), 2, 3)).copy()
        poses[:, :, 0] += shift[:, None]
        case = SimpleNamespace(energies=np.arange(len(shift)), modes=[2, 3], poses=poses,
                               reference=reference, key="synthetic")
        rows = sampling.choice_examples(case, molecule)
        np.testing.assert_array_equal(rows["orbit"], sampling.orbits(molecule))
        np.testing.assert_array_equal(rows["permutation"], [1, 0])
        np.testing.assert_array_equal(rows["lengths"], [5, 5])
        np.testing.assert_array_equal(rows["positions"].reshape(2, 5),
                                      [[0, 2, 6, 8, 9], [0, 2, 6, 8, 9]])
        np.testing.assert_array_equal(rows["labels"].reshape(2, 5), [[1, 1, 0, 0, 0]] * 2)
        np.testing.assert_array_equal(rows["null"].reshape(2, 5), [[1] * 5, [0] * 5])

    def test_rigid_selection_and_symmetry_ties(self):
        xyz = np.zeros((40, 2, 3), dtype=np.float32)
        xyz[:, :, 1] = np.arange(40)[:, None]
        energy = np.arange(40, dtype=np.float32)
        modes = np.arange(32, 40)
        distances = np.r_[np.repeat([.8, 1.5, 2.3, 3.2], 4), np.full(24, 5.)]
        selected = sampling.rigid_selection(energy, modes, xyz, distances)
        np.testing.assert_array_equal(selected, np.r_[modes, np.arange(16)])
        ref = np.array([[0., 0., 0.], [2., 0., 0.]])
        reversed_xyz = ref[None, ::-1, :]
        ambiguous = np.array([[[1., 0., 0.], [1., 0., 0.]]])
        aligned, error, mapping = sampling.nearest_reference(
            np.r_[reversed_xyz, ambiguous], ref, np.array([[0, 1], [1, 0]]))
        np.testing.assert_array_equal(mapping, [1, 0])
        np.testing.assert_array_equal(error, [0., 1.])
        np.testing.assert_array_equal(aligned[0], reversed_xyz[0])

    def test_training_weights_and_schedules(self):
        keys = [{"directory": name, "component_id": group}
                for name, group in (("a", "r"), ("b", "r"), ("c", "s"))]
        samples = [(row, np.ones((n, 2), dtype=np.float16), np.tile([1, 0], n // 2), lengths)
                   for row, n, lengths in zip(keys, (4, 2, 4), ([2, 2], [2], [4]), strict=True)]
        samples = [(row, x, y, np.asarray(lengths)) for row, x, y, lengths in samples]
        _, weights, _, groups = choice_fit.assemble(samples, keys, np.array([0, 1]))
        factor = 1. / np.sqrt(2)
        expected = np.array([factor / 2] * 4 + [factor] * 2 + [1.] * 4)
        np.testing.assert_allclose(weights, expected / expected.mean())
        self.assertEqual(groups, [2, 2, 2, 4])
        self.assertEqual(choice_fit.parameters(4)["seed"], 1745)
        self.assertTrue(choice_fit.parameters(0)["force_col_wise"])
        rigid = rigid_rows.weights([{"key": row["directory"], "component": row["component_id"]}
                                   for row in keys])
        np.testing.assert_allclose(list(rigid.values()), [factor / ((2 * factor + 1) / 3)] * 2
                                   + [1. / ((2 * factor + 1) / 3)])


if __name__ == "__main__":
    unittest.main()
