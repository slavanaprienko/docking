"""Exercise the public pocket workflow, including user-supplied co-crystals."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.run import place
from fixed_dock.interactions import load_rows, poses
from fixed_dock.inputs import PROTONATION_TAG
from fixed_dock.residue_contacts import CHANNELS, ContactReceptor, _ligand_roles, contacts
from fixed_dock.templates import alignment, deposited_ligand, load_contacts, load_pocket


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = ROOT / "benchmarks/structures/3HS4.cif"
LIGAND = ROOT / "benchmarks/components/AZM.cif"
SECOND = ROOT / "benchmarks/astex/structures/1OQ5.cif"
SECOND_CCD = ROOT / "benchmarks/astex/components/CEL.cif"
ENGINE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))
ARCHIVE = Path(os.environ.get("FIXED_DOCK_ARCHIVE_BINARY", ENGINE.with_name("fixed-dock-pose-archive")))


class TestHistoryWorkflow(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.pocket = self.work / "pocket"

    def cli(self, *values, status=0):
        command = [sys.executable, "-m", "fixed_dock.history", *map(str, values)]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(run.returncode, status, run.stderr + run.stdout)
        return run

    def prepare(self):
        self.cli("prepare", "--receptor", STRUCTURE, "--chain", "A", "--cocrystal-instance", "D",
                 "--template", STRUCTURE, "A", "D", LIGAND, "--template", SECOND, "A", "C",
                 SECOND_CCD, "--out-dir", self.pocket)

    def test_supplied_charges_and_resonance(self):
        for smiles, cations, anions in [
                ("CN", 0, 0), ("CC(=O)O", 0, 0), ("C[NH3+]", 1, 0), ("CC(=O)[O-]", 0, 2),
                ("OP(=O)(O)[O-]", 0, 2), ("CS([O-])(=O)=O", 0, 3),
                ("C[NH+]=C(N)N", 3, 0), ("C[N+](=O)[O-]", 0, 0)]:
            with self.subTest(smiles=smiles):
                roles = _ligand_roles(Chem.MolFromSmiles(smiles), supplied=True)
                np.testing.assert_array_equal(roles[:, 2:4].sum(axis=0), [cations, anions])
        # The previously evaluated untagged contact prior is unchanged.
        self.assertEqual(_ligand_roles(Chem.MolFromSmiles("CN"))[:, 2].sum(), 1)
        self.assertEqual(_ligand_roles(Chem.MolFromSmiles("CC(=O)O"))[:, 3].sum(), 2)

    def test_histidine_annotations_change_only_polar_roles(self):
        source = gemmi.cif.read(str(STRUCTURE))
        block = source.sole_block()
        block.set_pair("_fixed_dock_prep.schema", "histidine-v1")
        block.set_pair("_fixed_dock_prep.pH", "7")
        table = block.init_loop("_fixed_dock_histidine.",
                                ["model", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "state"])
        table.add_row(["1", "A", "4", "?", "HID"])
        table.add_row(["1", "A", "10", "?", "HIE"])
        table.add_row(["1", "A", "15", "?", "HIP"])
        destination = self.work / "annotated.cif"
        source.write_file(str(destination))
        base = ContactReceptor.read(STRUCTURE, "A")
        adjusted = ContactReceptor.read(destination, "A")
        np.testing.assert_array_equal(base.coordinates, adjusted.coordinates)
        np.testing.assert_array_equal(base.roles[:, 3:], adjusted.roles[:, 3:])
        for label, expected in [("4", [1, 1, 0]), ("10", [1, 1, 0]), ("15", [2, 0, 2])]:
            index = next(i for i, r in enumerate(base.residues) if r.label_seq == label)
            ring = (base.residue_index == index) & base.roles[:, 5] & base.roles[:, 0]
            np.testing.assert_array_equal(adjusted.roles[ring, :3].sum(axis=0), expected)

    @skipUnless(ARCHIVE.is_file(), "Build fixed-dock-pose-archive")
    def test_contacts_use_effective_protonation_per_ligand(self):
        self.prepare()
        tagged = gemmi.cif.read(str(LIGAND))
        tagged.sole_block().set_pair(PROTONATION_TAG, "supplied")
        path = self.work / "tagged.cif"
        tagged.write_file(str(path))
        for mode, expected in [("auto", ["supplied", "infer"]), ("infer", ["infer", "infer"])]:
            run = self.work / mode
            self.cli("dock", "--pocket", self.pocket, "--archive-binary", ARCHIVE, "--contact-prior",
                     "--ligand", path, "--ligand", LIGAND, "--ligand-protonation", mode, "--out-dir", run)
            rows = [json.loads(line) for line in (run / "ranking.jsonl").read_text().splitlines()]
            self.assertEqual([r["ligand_protonation"] for r in rows], expected)
            self.assertTrue(all(r["contacts_used"] for r in rows))

    def test_fit_requires_an_identifiable_pocket(self):
        rng = np.random.default_rng(0)
        points = rng.normal(size=(40, 3)) * 3.
        sequence = tuple(["GLY", "TRP"] * 20)
        matrix = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        offset = np.array([7., 3., 11.])
        mobile = (points - offset) @ matrix.T
        anchor = ("A", sequence, points)
        result = alignment(anchor, ("B", sequence, mobile), np.zeros(3))
        np.testing.assert_allclose(result["rotation"], matrix, atol=1e-10)
        np.testing.assert_allclose(result["shift"], offset, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "correspondence"):
            alignment(anchor, ("B", ("ALA",) * 40, mobile), np.zeros(3))
        with self.assertRaisesRegex(ValueError, "unique"):
            alignment(anchor, ("B", sequence, np.zeros_like(points)), np.zeros(3))

    def test_protein_alignment_and_relocated_pocket(self):
        self.prepare()
        moved = self.work / "other" / "portable"
        shutil.move(self.pocket, moved)
        _, profile, templates = load_pocket(moved)
        self.assertEqual(profile["alignment_chain"], "A")
        self.assertEqual(len(templates), 2)
        self.assertLess(templates[0].alignment_rmsd, 1e-6)
        self.assertAlmostEqual(templates[1].alignment_rmsd, .132238, places=5)
        (moved / "template-2.mol").write_text("")
        with self.assertRaisesRegex(ValueError, "Modified template"):
            load_pocket(moved)

    def test_contacts_are_observed_in_the_source_protein(self):
        self.prepare()
        receptor, profile, templates = load_pocket(self.pocket)
        protein, library = load_contacts(self.pocket, profile, receptor)
        self.assertEqual(list(library), [t.source_id for t in templates])
        first = templates[0]
        coords = np.stack([first.coordinates, first.coordinates + 120.])
        original, distant = contacts(protein, first.molecule, coords)
        self.assertFalse(distant.any())
        self.assertTrue(original[:, 5:].any())
        np.testing.assert_allclose(original, library[first.source_id], atol=1.e-5)
        text = (self.pocket / "residue-contacts.tsv").read_text().splitlines()
        self.assertEqual(text[0].split("\t")[-9:], list(CHANNELS))
        self.assertEqual(len(text) - 1, sum(v.any(axis=1).sum() for v in library.values()))
        (self.pocket / "contacts.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Modified template contacts"):
            load_contacts(self.pocket, profile, receptor)

    @skipUnless(ARCHIVE.is_file(), "Build fixed-dock-pose-archive")
    def test_guided_contacts_and_missing_core_fallback(self):
        self.prepare()
        run = self.work / "guided"
        self.cli("dock", "--pocket", self.pocket, "--archive-binary", ARCHIVE,
                 "--smiles", "CCC(=O)Nc1nnc(S(N)(=O)=O)s1", "--smiles", "CCO",
                 "--guided", "--contact-prior", "--save-archives", "--out-dir", run)
        guided, small = [json.loads(s) for s in (run / "ranking.jsonl").read_text().splitlines()]
        self.assertGreater(guided["guided_starts"], 0)
        self.assertGreater(guided["added_poses"], 0)
        self.assertEqual(small["guide_maps"], 0)
        self.assertEqual(small["pool"], small["base_pool"])
        for row in (guided, small):
            self.assertTrue(row["contacts_used"])
            self.assertTrue(row["contact_sources"])
            self.assertEqual(row["pool"], row["base_pool"] + row["added_poses"])
            with np.load(run / "archives" / f"candidate_{row['index']}.npz", allow_pickle=False) as data:
                self.assertEqual(len(data["contact_overlap"]), row["pool"])
                self.assertTrue(np.isfinite(data["contact_overlap"]).all())
                self.assertEqual(len(data.get("extra_stages", ())), row["added_poses"])
                self.assertTrue(all(0 <= idx < row["pool"] for idx in row["final_order"]))

    def test_pdb_author_residue_and_aligned_sdf(self):
        mol, xyz, _ = deposited_ligand(STRUCTURE, "D", LIGAND)
        bound, pdb = self.work / "bound.sdf", self.work / "complex.pdb"
        gemmi.read_structure(str(STRUCTURE)).write_pdb(str(pdb))
        with Chem.SDWriter(str(bound)) as f:
            f.write(place(mol, xyz))
        cmd = ("prepare", "--receptor", pdb, "--chain", "A", "--center", *xyz.mean(axis=0))
        fail = self.cli(*cmd, "--template", pdb, "A", "A", LIGAND, "--out-dir", self.pocket, status=2)
        self.assertIn("chain:residue", fail.stderr)
        self.assertFalse(self.pocket.exists())
        self.cli(*cmd, "--template", pdb, "A", "A:701", LIGAND,
                 "--bound", bound, "--out-dir", self.pocket)
        _, _, templates = load_pocket(self.pocket)
        self.assertEqual(len(templates), 2)
        np.testing.assert_allclose(templates[0].coordinates, templates[1].coordinates, atol=.0001)
        self.cli(*cmd, "--bound", bound, "--out-dir", self.pocket, status=2)
        with Chem.SDWriter(str(bound)) as f:
            f.write(place(mol, xyz + 100.))
        rejected = self.cli(*cmd, "--bound", bound, "--out-dir", self.work / "bad", status=2)
        self.assertIn("does not occupy", rejected.stderr)

    @skipUnless(ARCHIVE.is_file(), "Build fixed-dock-pose-archive")
    def test_query_exclusion_rankings_and_pose_exports(self):
        self.prepare()
        run = self.work / "run"
        self.cli("dock", "--pocket", self.pocket, "--archive-binary", ARCHIVE,
                 "--ligand", LIGAND, "--smiles", "[Na+].[Cl-]", "--smiles", "CCO",
                 "--save-archives", "--modes", 3, "--out-dir", run, status=1)
        rows = load_rows(run, None)
        self.assertEqual([r["index"] for r in rows], ["1", "3"])
        meta = [json.loads(s) for s in (run / "ranking.jsonl").read_text().splitlines()]
        self.assertEqual(meta[0]["rejected"][0]["status"], "identical_query_graph")
        self.assertEqual(len(meta[0]["templates"]), 1)
        self.assertEqual(len(meta[1]["templates"]), 2)
        library = gemmi.cif.read_file(str(run / "prepared/library.cif"))
        for row, note in zip(rows, meta, strict=True):
            archive = run / "archives" / f"candidate_{row['index']}.npz"
            sdf = Chem.SDMolSupplier(str((run / row["pose_file"]).with_suffix(".sdf")))
            models = list(poses(run, row, library, None))
            self.assertEqual(len(models), 3)
            self.assertEqual(len(sdf), 3)
            with np.load(archive, allow_pickle=False) as data:
                indices = note["final_order"][:3]
                self.assertEqual(np.float32(row["score"]), data["native_energy"][indices[0]])
                for j, (_, mol) in enumerate(models):
                    expected = data["poses_A"][indices[j]]
                    np.testing.assert_array_equal(mol.GetConformer().GetPositions().astype("f"), expected)
                    np.testing.assert_allclose(sdf[j].GetConformer().GetPositions(), expected, atol=.000051, rtol=0)
