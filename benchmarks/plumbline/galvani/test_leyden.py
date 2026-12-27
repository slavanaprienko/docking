"""Regression checks for the two receptor-only Leyden commands."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.plumbline.waterline import SEARCH
from docking.plumbline.engine import BINARY, Input
from docking.plumbline.leyden import AMBER, counts, reduce_path
from docking.refine._prepared import reuse_receptor
from . import bank, leyden, prepare, predict, reservoir, sample


ROOT = Path(__file__).resolve().parents[3]
LIGAND = ROOT / "benchmarks/components/BEN.cif"
CENTER = [-1.759, 14.461, 16.916]
SIZE = [20.0, 20.0, 20.0]


class TestLeyden(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.bank = self.home / "receptor"
        self.out = self.home / "docked"

    def dependencies(self):
        amber = os.getenv("GALVANI_AMBER", AMBER)
        reduce = reduce_path(os.getenv("GALVANI_REDUCE"))
        if not leyden.which(str(reduce)):
            self.skipTest("Build Reduce or set DOCKING_REDUCE for integration")
        self.amber = Path(amber)
        self.reduce = reduce
        structure = gemmi.read_structure(str(ROOT / "benchmarks/structures/3PTB.cif"))
        structure.remove_ligands_and_waters()
        self.pdb = self.home / "protein.pdb"
        self.cif = self.home / "protein.cif"
        structure.write_pdb(str(self.pdb))
        structure.make_mmcif_document().write_file(str(self.cif))

    def test_atomic_output(self):
        with self.assertRaisesRegex(ValueError, "deliberate"):
            with leyden.new_folder(self.bank) as out:
                (out / "temp").touch()
                raise ValueError("deliberate")
        self.assertFalse(self.bank.exists())
        with leyden.new_folder(self.bank) as out:
            (out / "preserve").touch()
        with self.assertRaises(FileExistsError):
            with leyden.new_folder(self.bank):
                self.fail("Overwrote an existing folder")
        self.assertTrue((self.bank / "preserve").exists())

    def test_calibration(self):
        equation, weights, fitted, binary = leyden.equation()
        self.assertEqual(len(equation.residual), 23)
        self.assertEqual(len(equation.contact), 410)
        self.assertEqual(len(weights["lugsail"].weights), 410)
        self.assertEqual(
            counts(equation, weights),
            dict(
                parameters=521,
                nomination_coefficients=410,
                fitted_parameters=911,
                total_parameters=931,
            ),
        )
        self.assertEqual(
            tuple(sample.PARTS[i] for i in equation.needs), ("amber", "oriented")
        )
        self.assertEqual((len(fitted), len(binary)), (64, 64))

    def test_reject_wrong_table(self):
        bad = self.home / "table"
        bad.write_text("wrong AMBER table\n")
        with self.assertRaisesRegex(ValueError, "AMBER.DAT"):
            leyden.build(self.home / "missing", self.bank, bad, "sh")
        self.assertFalse(self.bank.exists())

    def test_cache_requires_no_other_states(self):
        self.dependencies()
        with (
            mock.patch.object(prepare, "pka", side_effect=AssertionError),
            mock.patch.object(prepare, "hydrogens", wraps=prepare.hydrogens) as h,
        ):
            leyden.build(self.pdb, self.bank, self.amber, self.reduce)
            self.assertEqual(h.call_count, 1)
            self.assertEqual(h.call_args.args[-1], "orient")
        source, env, stamp = leyden.read_cache(self.bank)
        self.assertEqual(source.read_bytes(), self.pdb.read_bytes())
        self.assertEqual(stamp["residues"], 223)
        self.assertFalse(env["available"])
        self.assertNotIn("flipped_h", env)
        self.assertGreater(stamp["polar_h"], 0)
        for path in (source, self.bank / "fields.npz"):
            data = path.read_bytes()
            path.write_bytes(data + b"x")
            with self.assertRaisesRegex(ValueError, "changed"):
                leyden.read_cache(self.bank)
            path.write_bytes(data)

    def test_same_as_full_comparison(self):
        self.dependencies()
        if not BINARY.is_file():
            self.skipTest("Build the native archive executable")
        doc = json.loads((leyden.HERE / "evidence/models.json").read_bytes())
        _, weights, _, _ = leyden.equation()
        equations = predict.compile_equations(
            doc["models"], tuple(weights["lugsail"].weights)
        )
        for receptor in (self.cif, self.pdb):
            with self.subTest(format=receptor.suffix):
                folder = self.home / ("bank" + receptor.suffix)
                out = self.home / ("out" + receptor.suffix)
                leyden.build(receptor, folder, self.amber, self.reduce)
                leyden.dock(folder, LIGAND, CENTER, SIZE, out)
                record = json.loads((out / "report.json").read_bytes())
                _, light, stamp = leyden.read_cache(folder)
                pdb = prepare.identity(receptor)[0]
                atoms = prepare.parse_atoms(pdb)
                order = {k: i for i, k in enumerate(prepare.residues(atoms))}
                state = {
                    k: prepare.hydrogens(pdb, atoms, order, self.reduce, k)
                    for k in prepare.VARIANTS
                }
                # Assign a distinct pKa at every Asp, so an accidental dependence
                # on titration states would also affect the full comparison.
                state["pka"] = [
                    [i, c, 9.0, False]
                    for i, c in enumerate(prepare.residues(atoms).values())
                    if c == "ASP"
                ]
                protein = bank.Protein(prepare.digest(pdb.encode()), atoms, state, {})
                self.assertEqual(protein.key, stamp["canonical"])
                full, _ = reservoir.representation(protein, self.amber)
                self.assertTrue(full["available"])
                self.assertFalse(
                    np.array_equal(full["charge"][:, 2], light["charge"][:, 2])
                )
                np.testing.assert_array_equal(
                    full["charge"][:, :2], light["charge"][:, :2]
                )
                for key in light.keys() - {"available", "charge"}:
                    np.testing.assert_array_equal(light[key], full[key])
                with TemporaryDirectory() as work, reuse_receptor():
                    case = Input.prepare(
                        receptor, LIGAND, CENTER, SIZE, Path(work), cofactors=True
                    )
                    pool = case.search(**SEARCH, force=weights["force"])
                    wall = case.obstacles.penalty(case.graph, pool["poses_A"])
                    arrays = sample.design(case, pool, weights, full, wall)
                    votes = predict.vote(case.graph, arrays, equations)
                    selected, point, failed = votes[leyden.MODEL]
                    self.assertFalse(failed)
                    self.assertEqual(record["selected"], selected)
                    expected = Path(work) / "full.sdf"
                    case.write(
                        expected, point[None], [0], guard=True, strain_guard=True
                    )
                    self.assertEqual(
                        expected.read_bytes(), (out / "pose.sdf").read_bytes()
                    )
                mols = list(Chem.SDMolSupplier(str(out / "pose.sdf")))
                self.assertEqual(len(mols), 1)
                self.assertEqual(mols[0].GetNumHeavyAtoms(), 9)
                self.assertEqual(mols[0].GetIntProp("rank"), 1)
                self.assertEqual(record["nominees"], sample.LIMIT)
                self.assertEqual(record["model"], leyden.MODEL)
                self.assertEqual(record["search"], SEARCH)
