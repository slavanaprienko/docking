"""Synthetic tests for rigid model decoding, configuration, and geometry."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import adjust, _native
from ._inputs import ATOM_FIELDS
from ._models import FEATURE_SHA256, FOLDS, FORMAT, MAGIC, MODEL_SCHEMA, WEIGHT_DTYPE, decode, load
from ._native import features, library

CCD = """data_LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 0 0 0
C2 C 0 1.5 0 0
O1 O 0 0 1.5 0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
C1 O1 SING
"""


def _data():
    weights = {key: np.zeros(shape, dtype=WEIGHT_DTYPE) for key, shape in MODEL_SCHEMA.items()}
    weights["head_bias"][33] = .6  # Move toward the nearest receptor atom.
    return MAGIC + b"".join(weight.tobytes() for weight in weights.values())


def _write_models(path, data, name_override=None):
    entries = []
    for fold in range(FOLDS):
        name = f"fold-{fold}.bin"
        (path / name).write_bytes(data)
        entries.append({"file": name_override if fold == 0 and name_override else name,
                        "sha256": sha256(data).hexdigest()})
    manifest = {"format": FORMAT, "feature_sha256": FEATURE_SHA256, "folds": entries}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _write_receptor(path, xyz):
    rows = ["data_RECEPTOR", "loop_"]
    rows.extend("_atom_site." + field for field in ATOM_FIELDS)
    for i, (x, y, z) in enumerate(xyz):
        chain = "A" if i < 2 else "B"
        rows.append(f"ATOM C CB ALA {chain} 1 {i + 1} . {x} {y} {z} 1 1 {chain} {i + 1} ?")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _pair_distances(x):
    return np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)


class ModelTests(unittest.TestCase):
    def test_bounded_model_reader(self):
        data = _data()
        self.assertEqual(len(decode(data)), 3)
        for malformed in (b"\0" + data[1:], data[:-1], data + b"\0"):
            with self.assertRaisesRegex(ValueError, "header or length"):
                decode(malformed)
        invalid = MAGIC + np.array([np.nan], dtype=WEIGHT_DTYPE).tobytes() + data[len(MAGIC) + 4:]
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            decode(invalid)
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp)
            _write_models(path, data, "../fold.bin")
            with self.assertRaisesRegex(ValueError, "fold entry"):
                load(path)
            _write_models(path, data)
            (path / "fold-0.bin").write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "checksum"):
                load(path)
            (path / "fold-0.bin").write_bytes(data + b"\0")
            with self.assertRaisesRegex(ValueError, "size limit"):
                load(path)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        _write_models(self.path, _data())
        self.receptor = self.path / "receptor.cif"
        self.receptor_xyz = np.array([[0, 0, 0], [-2, 1, 1], [12, 0, 0], [13, 2, 0]], float)
        _write_receptor(self.receptor, self.receptor_xyz)
        self.ligand = self.path / "ligand.cif"
        self.ligand.write_text(CCD, encoding="utf-8")
        self.names = np.array(["C1", "C2", "O1"])
        self.xyz = np.array([[[5, 1, 0], [6.5, 1, 0], [5, 2.5, 0]],
                             [[1, 1, 0], [2.5, 1, 0], [1, 2.5, 0]]], float)

    def test_guard_atom_order_and_chain(self):
        result, diag = adjust(self.receptor, self.ligand, self.names, self.xyz, self.path, chain="A")
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(diag["factors"], [1., 0.])
        self.assertGreater(diag["rmsd"][0], 0.)
        self.assertEqual(diag["rmsd"][1], 0.)
        self.assertLessEqual(max(diag["rmsd"]), .85)
        json.dumps(diag, allow_nan=False)
        np.testing.assert_allclose(_pair_distances(result), _pair_distances(self.xyz), atol=1e-12)
        other, report = adjust(self.receptor, self.ligand, self.names[::-1], self.xyz[:, ::-1],
                               self.path, chain="A")
        np.testing.assert_array_equal(result, other[:, ::-1])
        self.assertEqual(diag, report)
        chain_b, _ = adjust(self.receptor, self.ligand, self.names, self.xyz, self.path, chain="B")
        self.assertFalse(np.array_equal(chain_b, result))
        with self.assertRaisesRegex(ValueError, "chain selection"):
            adjust(self.receptor, self.ligand, self.names, self.xyz, self.path, chain="C")
        with self.assertRaisesRegex(ValueError, "unique CCD"):
            adjust(self.receptor, self.ligand, ["C1", "C1", "O1"], self.xyz, self.path)
        with self.assertRaisesRegex(ValueError, "1 to 24"):
            adjust(self.receptor, self.ligand, self.names, np.tile(self.xyz, (13, 1, 1)), self.path)

    def test_rotated_and_translated_system(self):
        # Orthogonal coordinate permutation preserves the component-wise half rounding.
        rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        translation = [12., -4., 30.]
        reference, diag = adjust(self.receptor, self.ligand, self.names, self.xyz, self.path)
        _write_receptor(self.receptor, self.receptor_xyz @ rotation + translation)
        moved, transformed = adjust(self.receptor, self.ligand, self.names,
                                    self.xyz @ rotation + translation, self.path)
        np.testing.assert_allclose(moved, reference @ rotation + translation, atol=1e-12, rtol=0)
        self.assertEqual(diag["factors"], transformed["factors"])
        np.testing.assert_allclose(diag["rmsd"], transformed["rmsd"], atol=1e-12, rtol=0)

    def test_general_rotation_of_native_direction_features(self):
        native = library()
        receptor = np.array([[2.6, 0., 0., -1., 0., 0., 1.5, 0., 0., 1., -.5],
                             [-2.7, .5, 0., 1., 0., 0., 1.5, 0., 1., 0., .75],
                             [1., -2.5, 1., 0., 0., 0., 1.5, 1., 0., 0., 0.]])
        poses = np.array([[[0., 0., 0., 1., 0., 0., 1.5, 0., 1., 0., 1.]]])
        rotation, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        translation = [18., 2., -14.]

        def transform(x):
            copy = x.copy()
            copy[..., :3] = x[..., :3] @ rotation + translation
            copy[..., 3:6] = x[..., 3:6] @ rotation
            return copy

        s, v = features(native, receptor, poses)
        rotated_s, rotated_v = features(native, transform(receptor), transform(poses))
        np.testing.assert_allclose(s, rotated_s, atol=1e-7, rtol=0)
        np.testing.assert_allclose(v @ rotation, rotated_v, atol=1e-7, rtol=0)


class LibraryLookupTests(unittest.TestCase):
    def test_checkout_and_installation_without_environment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            module = root / "fixed_dock/refine/rigid/_native.py"
            with patch.object(_native, "__file__", str(module)), \
                    patch.object(_native.sys, "platform", "linux"), \
                    patch.dict(_native.os.environ, {"FIXED_DOCK_RIGID_LIBRARY": ""}):
                name = "libfixed-dock-rigid.so"
                build = root / "build" / name
                local = module.with_name(name)
                installed = root / "prefix/lib" / name
                binary = root / "prefix/bin/fixed-dock-pose-archive"
                with self.assertRaisesRegex(ValueError, "FIXED_DOCK_BUILD_POSE_REFINER"):
                    _native.native_path()
                for file in (local, build, installed):
                    file.parent.mkdir(parents=True)
                    file.touch()
                self.assertEqual(_native.native_path(), build)
                self.assertEqual(_native.native_path(None, binary), installed)
                build.unlink()
                self.assertEqual(_native.native_path(), local)

    def test_explicit_path_precedes_environment_and_invalid_overrides_fail(self):
        with TemporaryDirectory() as tmp:
            a, b = (Path(tmp).resolve() / n for n in ("a", "b"))
            a.touch()
            b.touch()
            with patch.dict(_native.os.environ, {"FIXED_DOCK_RIGID_LIBRARY": str(a)}):
                self.assertEqual(_native.native_path(), a)
                self.assertEqual(_native.native_path(b), b)
                with self.assertRaises(ValueError):
                    _native.native_path(b.parent)
                b.unlink()
                with self.assertRaises(FileNotFoundError):
                    _native.native_path(b)


if __name__ == "__main__":
    unittest.main()
