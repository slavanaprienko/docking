"""Synthetic tests for the model reader and receptor-chain inference API."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import shift
from ._environment import FEATURE_INDEX, FEATURE_NAMES
from ._site_inputs import ATOM_FIELDS
from ._trees import FEATURE_SHA256, MAGIC, TREE_COUNT, TREE_DTYPE, Forest, load_forests

CCD = """data_LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
C1 C 0
O1 O 0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 SING
"""


def _trees():
    trees = np.zeros(TREE_COUNT, dtype=TREE_DTYPE)
    trees["leaves"] = 2
    trees["feature"][:, 0] = FEATURE_INDEX["nearest_receptor_A"]
    trees["threshold"][:, 0] = 3
    trees["left"][:, 0] = -1
    trees["right"][:, 0] = -2
    trees["value"][:, :2] = [-1, 1]
    return trees


def _write_models(path, data, name_override=None):
    folds = []
    for i in range(5):
        name = f"fold-{i}.bin"
        (path / name).write_bytes(data)
        folds.append({"file": name_override if i == 0 and name_override else name,
                      "sha256": sha256(data).hexdigest()})
    manifest = {"format": "docking-choice-v1", "feature_sha256": FEATURE_SHA256,
                "folds": folds}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class ModelTests(unittest.TestCase):
    def _directory(self):
        tmp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_scalar_numerical_splits(self):
        model = Forest.from_bytes(MAGIC + _trees().tobytes())
        values = np.zeros((3, len(FEATURE_NAMES)), dtype=np.float32)
        values[:, FEATURE_INDEX["nearest_receptor_A"]] = [0, 3, 4]
        np.testing.assert_array_equal(model.predict(values), [-128, -128, 128])
        values[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict(values)

    def test_malformed_trees(self):
        trees = _trees()
        valid = MAGIC + trees.tobytes()
        for data in (valid[:-1], valid + b"\0", b"X" + valid[1:]):
            with self.assertRaisesRegex(ValueError, "header or length"):
                Forest.from_bytes(data)
        trees["left"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "child"):
            Forest.from_bytes(MAGIC + trees.tobytes())
        trees = _trees()
        trees["threshold"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            Forest.from_bytes(MAGIC + trees.tobytes())

    def test_manifest_path_and_size_checks(self):
        directory = self._directory()
        data = MAGIC + _trees().tobytes()
        _write_models(directory, data, "../unused.bin")
        with self.assertRaisesRegex(ValueError, "manifest entry"):
            load_forests(directory)
        _write_models(directory, data)
        (directory / "fold-0.bin").write_bytes(data + b"\0")
        with self.assertRaisesRegex(ValueError, "size limit"):
            load_forests(directory)
        (directory / "fold-0.bin").write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_forests(directory)

    def test_input_validation_and_chain_selection(self):
        path = self._directory()
        receptor, ligand = path / "receptor.cif", path / "ligand.cif"
        rows = ["data_RECEPTOR", "loop_"]
        rows.extend("_atom_site." + field for field in ATOM_FIELDS)
        rows.extend(("ATOM C CB ALA A 1 1 . 0 0 0 1 1 alpha 1 ?",
                     "ATOM C CB ALA B 1 1 . 10 0 0 1 1 beta 1 ?"))
        receptor.write_text("\n".join(rows) + "\n", encoding="utf-8")
        ligand.write_text(CCD, encoding="utf-8")
        _write_models(path, MAGIC + _trees().tobytes())
        pool = {"poses_A": np.array([[[x, 1, 0], [x, 2.4, 0]]
                                     for x in np.linspace(0, 10, 60)], dtype=np.float32),
                "native_energy": np.arange(60, dtype=np.float32),
                "baseline_indices": [5, 4, 3],
                "ccd_names": ["C1", "O1"]}
        selected = [57, 1, 29, 57]
        chain_a = shift(receptor, ligand, pool, selected, path, chain="A")
        with_summary, summary = shift(receptor, ligand, pool, selected, path, chain="A", return_summary=True)
        np.testing.assert_array_equal(chain_a, with_summary)
        self.assertEqual(summary.shape[0], len(selected))
        self.assertTrue(np.isfinite(summary).all())
        np.testing.assert_array_equal(summary[0], summary[-1])
        chain_b = shift(receptor, ligand, pool, selected, path, chain="B")
        all_chains = shift(receptor, ligand, pool, selected, path)
        self.assertEqual(chain_a.dtype, np.float32)
        self.assertEqual(chain_a.shape, (len(selected),))
        self.assertEqual(chain_a[0], chain_a[-1])
        self.assertFalse(np.array_equal(chain_a, chain_b))
        self.assertFalse(np.array_equal(chain_a, all_chains))
        with self.assertRaisesRegex(ValueError, "requested receptor chain"):
            shift(receptor, ligand, pool, selected, path, chain="alpha")
        with self.assertRaisesRegex(ValueError, "candidate"):
            shift(receptor, ligand, pool, [-1], path)
        with self.assertRaisesRegex(ValueError, "CCD atom order"):
            shift(receptor, ligand, dict(pool, ccd_names=["O1", "C1"]), selected, path)


if __name__ == "__main__":
    unittest.main()
