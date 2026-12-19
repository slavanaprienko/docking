"""Feature order and frame checks using bundled receptor and ligand files."""

import ctypes
from pathlib import Path
import unittest

import numpy as np

from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.receptor import pocket_center

from ..rigid import _native
from . import FAMILIES, NAMES, _ligand_spec, _protein_rows, compute, encode


ROOT = Path(__file__).resolve().parents[3]
RECEPTOR = ROOT / "benchmarks/structures/3PTB.cif"
LIGAND = ROOT / "benchmarks/components/BEN.cif"


class PhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = _native.library()
        graph = heavy_graph(read_ccd(LIGAND)[0])
        cls.names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        ideal = graph.GetConformer().GetPositions()
        origin = pocket_center(RECEPTOR, "A", None, "C", None)
        center = ideal - ideal.mean(axis=0) + origin
        cls.xyz = np.stack((center, center + [.45, -.15, .3]))

    def test_bundled_inputs_and_explicit_native_handle(self):
        self.assertEqual(len(NAMES), 890)
        self.assertEqual(len(set(NAMES)), 890)
        self.assertEqual(tuple(FAMILIES.count(name) for name in ("radial", "polar", "burial", "angular")),
                         (600, 100, 60, 130))
        raw = ctypes.CDLL(str(_native.native_path()))
        encoded = encode(RECEPTOR, LIGAND, self.names, self.xyz, native=raw, chain="A")
        self.assertEqual(encoded.names, self.names)
        self.assertEqual(encoded.matrix().shape, (2, 890))
        self.assertEqual(encoded.matrix().dtype, np.float64)
        self.assertTrue(np.isfinite(encoded.matrix()).all())
        self.assertGreater(np.count_nonzero(encoded.matrix()), 30)
        np.testing.assert_array_equal(encoded.matrix(), encode(RECEPTOR, LIGAND, self.names, self.xyz,
                                                              native=self.library, chain="A").matrix())
        joined = encoded.with_poses(self.xyz[::-1])
        np.testing.assert_array_equal(joined.matrix(), encoded.matrix()[::-1])

    def test_ligand_renumbering_and_global_frame(self):
        ordered = encode(RECEPTOR, LIGAND, self.names, self.xyz, native=self.library, chain="A")
        names = self.names[::-1]
        renumbered = encode(RECEPTOR, LIGAND, names, self.xyz[:, ::-1], native=self.library, chain="A")
        np.testing.assert_array_equal(renumbered.ligand[:, ::-1], ordered.ligand)
        np.testing.assert_allclose(renumbered.matrix(), ordered.matrix(), rtol=1.e-13, atol=1.e-13)
        rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        shift = np.array([2., -5., 6.])
        rec, lig = ordered.protein.copy(), ordered.ligand.copy()
        for rows in (rec, lig):
            rows[..., :3] = rows[..., :3] @ rotation + shift
            rows[..., 3:6] = rows[..., 3:6] @ rotation
        moved = compute(rec, lig, ordered.p_types, ordered.l_types, ordered.residues, native=self.library)
        np.testing.assert_allclose(moved, ordered.matrix(), rtol=1.e-11, atol=1.e-11)

    def test_chain_and_invalid_input(self):
        protein, roles, residues, info = _protein_rows(RECEPTOR, native=self.library, chain="A")
        self.assertEqual(len(protein), len(roles))
        self.assertEqual(len(protein), len(residues))
        self.assertTrue(all(r["label_chain"] == "A" for r in info if r["kind"] == "protein"))
        ligand = _ligand_spec(LIGAND, self.names, native=self.library)
        out = compute(protein, ligand.rows(self.xyz[:0]), roles, ligand.roles, residues, native=self.library)
        self.assertEqual(out.shape, (0, 890))
        far = ligand.rows(self.xyz + 200.)
        np.testing.assert_array_equal(compute(protein, far, roles, ligand.roles, residues, native=self.library), 0.)
        with self.assertRaises(ValueError):
            _protein_rows(RECEPTOR, native=self.library, chain="unavailable")
        with self.assertRaises(ValueError):
            _ligand_spec(LIGAND, self.names[:-1], native=self.library)
        with self.assertRaises(ValueError):
            compute(protein, far, roles, np.full(len(self.names), 10), residues, native=self.library)


if __name__ == "__main__":
    unittest.main()
