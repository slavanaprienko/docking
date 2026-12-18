"""Exercise native residue identity and public center selection on human fixtures."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "benchmarks"
CIF_3HS4 = EXAMPLES / "structures/3HS4.cif"
AZM = EXAMPLES / "components/AZM.cif"
CIF_1OQ5 = EXAMPLES / "astex/structures/1OQ5.cif"
CEL = EXAMPLES / "astex/components/CEL.cif"
NATIVE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))
LEGACY = os.environ.get("FIXED_DOCK_LEGACY_BINARY")
BOX = ("20", "20", "20")
SITE_FIELDS = ("Cartn_x", "Cartn_y", "Cartn_z")


def atom_rows(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    return block.get_mmcif_category("_atom_site.")


def point(sites, index):
    return tuple(float(sites[field][index]) for field in SITE_FIELDS)


def centroid(points):
    return tuple(math.fsum(axis) / len(points) for axis in zip(*points, strict=True))


def ligand_center(path, label_chain):
    sites = atom_rows(path)
    points = [point(sites, i) for i, (label, element, model) in enumerate(zip(
        sites["label_asym_id"], sites["type_symbol"], sites["pdbx_PDB_model_num"], strict=True))
        if label == label_chain and element not in ("H", "D") and model == "1"]
    return centroid(points)


def close_residues(path, center):
    sites = atom_rows(path)
    candidates = [(math.dist(point(sites, i), center), seq, point(sites, i))
                  for i, (chain, atom, seq, alt) in enumerate(zip(
                      sites["label_asym_id"], sites["label_atom_id"], sites["label_seq_id"],
                      sites["label_alt_id"], strict=True))
                  if chain == "A" and atom == "CA" and seq and not alt]
    return [(seq, xyz) for _, seq, xyz in sorted(candidates)[:2]]


@unittest.skipUnless(NATIVE.is_file(), "Build fixed-dock or set FIXED_DOCK_TEST_BINARY.")
class HumanResidueIdentityTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.directory = Path(workspace.name)
        self.center = ligand_center(CIF_3HS4, "D")

    def receptor(self, filename, *, omit=(), protein_only=False, edit=None, selected_alternate_only=False):
        document = gemmi.cif.read_file(str(CIF_3HS4))
        block = document.sole_block()
        sites = block.get_mmcif_category("_atom_site.", raw=True)
        protein = [i for i, entity in enumerate(sites["label_entity_id"]) if entity == "1"]
        if edit is not None:
            edit(sites, protein)
        if protein_only:
            sites = {field: [values[i] for i in protein] for field, values in sites.items()}
        if selected_alternate_only:
            selected = [i for i, alt in enumerate(sites["label_alt_id"]) if alt in ("?", ".", "A")]
            sites = {field: [values[i] for i in selected] for field, values in sites.items()}
        for field in omit:
            del sites[field]
        block.set_mmcif_category("_atom_site.", sites, raw=True)
        target = self.directory / filename
        document.write_file(str(target))
        return target

    def native(self, receptor, name, *, ligand=AZM, center=None, engine=NATIVE, expect_error=None):
        output = self.directory / (name + ".cif")
        result = subprocess.run(
            [engine.resolve(), "--receptor", receptor, "--ligand", ligand, "--chain", "A",
             "--center", *map(str, self.center if center is None else center), "--size", *BOX,
             "--threads", "1", "--seed", "1", "--modes", "3", "--out", output],
            cwd=ROOT, check=False, text=True, capture_output=True, timeout=45,
        )
        if expect_error is not None:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertRegex(result.stderr, expect_error)
            self.assertFalse(output.exists())
            return None
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(output.is_file())
        block = gemmi.cif.read_file(str(output)).sole_block()
        self.assertTrue(len(block.find_values("_fixed_dock_pose.score")))
        return output.read_bytes()

    def workflow(self, receptor, name, site, *, ligand=AZM):
        output = self.directory / name
        result = subprocess.run(
            [sys.executable, "-B", "-m", "fixed_dock", "--native", NATIVE.resolve(),
             "--receptor", receptor, "--ligand", ligand, "--chain", "A", *site, "--size", *BOX,
             "--threads", "1", "--seed", "1", "--modes", "3", "--out-dir", output],
            cwd=ROOT, check=False, text=True, capture_output=True, timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((output / "run.json").read_text())
        self.assertEqual(report["docked"], 1)
        pose = output / "poses" / "ligand-1-poses.cif"
        self.assertTrue(pose.is_file())
        return report["center"], pose.read_bytes()

    def assert_center(self, actual, expected):
        self.assertEqual(len(actual), 3)
        for observed, target in zip(actual, expected, strict=True):
            self.assertAlmostEqual(observed, target, places=9)

    def test_native_author_only_residue_numbering_replays_normal_pose(self):
        reference = self.native(CIF_3HS4, "native-normal")

        def reset_labels(sites, protein):
            for i in protein:
                sites["label_seq_id"][i] = "?" if i % 2 else "."

        for name, absent in (("missing-label-values", False), ("missing-label-column", True)):
            with self.subTest(name=name):
                variant = self.receptor(name + "-receptor.cif", edit=reset_labels,
                                        omit=("label_seq_id",) if absent else ())
                self.assertEqual(self.native(variant, name + "-poses"), reference)

    def test_native_rejects_selected_polymer_with_no_residue_number(self):
        label, _ = close_residues(CIF_3HS4, self.center)[0]

        def erase_numbering(sites, protein):
            for i in protein:
                if sites["label_seq_id"][i] == label:
                    sites["label_seq_id"][i] = "?"
                    sites["auth_seq_id"][i] = "."

        variant = self.receptor("unidentified-residue.cif", edit=erase_numbering)
        self.native(variant, "unidentified-residue-poses",
                    expect_error="protein atom has neither label_seq_id nor auth_seq_id")

    def test_label_only_protein_supports_native_and_site_residue_workflow(self):
        label, expected = close_residues(CIF_3HS4, self.center)[0]
        numbered = self.receptor("numbered-protein.cif", protein_only=True)
        variant = self.receptor("label-only-protein.cif", protein_only=True,
                                omit=("auth_asym_id", "auth_seq_id"))
        expected_pose = self.native(numbered, "numbered-protein-poses", center=expected)
        with self.subTest(layer="native"):
            self.assertEqual(self.native(variant, "label-only-native-poses", center=expected), expected_pose)
        with self.subTest(layer="workflow"):
            center, poses = self.workflow(variant, "label-only-site", ("--site-residues", label))
            _, reference = self.workflow(numbered, "numbered-explicit-site", ("--center", *map(str, expected)))
            self.assert_center(center, expected)
            self.assertEqual(poses, reference)

    def test_omitted_optional_atom_metadata_uses_first_model_defaults(self):
        numbered = self.receptor("with-metadata.cif", protein_only=True, selected_alternate_only=True)
        variant = self.receptor("without-metadata.cif", protein_only=True, selected_alternate_only=True,
                                omit=("pdbx_PDB_model_num", "occupancy", "label_alt_id", "pdbx_PDB_ins_code"))
        self.assertEqual(self.native(variant, "metadata-default-poses"), self.native(numbered, "metadata-control-poses"))
        label, expected = close_residues(CIF_3HS4, self.center)[0]
        center, poses = self.workflow(variant, "metadata-default-site", ("--site-residues", label))
        _, reference = self.workflow(numbered, "metadata-explicit-site", ("--center", *map(str, expected)))
        self.assert_center(center, expected)
        self.assertEqual(poses, reference)

    def test_author_insertion_codes_keep_two_distinct_pocket_residues(self):
        selected = close_residues(CIF_3HS4, self.center)
        codes = {label: code for (label, _), code in zip(selected, ("A", "B"), strict=True)}
        expected = centroid([xyz for _, xyz in selected])

        def assign_insertions(sites, protein):
            for i in protein:
                label = sites["label_seq_id"][i]
                if label in codes:
                    sites["auth_seq_id"][i] = "900"
                    sites["pdbx_PDB_ins_code"][i] = codes[label]
                    sites["label_seq_id"][i] = "?"

        variant = self.receptor("author-insertions.cif", edit=assign_insertions)
        plain = self.native(CIF_3HS4, "insertion-control", center=expected)
        self.assertEqual(self.native(variant, "insertions-native", center=expected), plain)
        center, poses = self.workflow(variant, "insertions-workflow", ("--site-residues", "900A", "900B"))
        _, reference = self.workflow(CIF_3HS4, "insertion-explicit-site", ("--center", *map(str, expected)))
        self.assert_center(center, expected)
        self.assertEqual(poses, reference)

    def test_pdb_author_cocrystal_matches_explicit_and_mmcif_centers(self):
        for structure, ligand, ligand_label in ((CIF_3HS4, AZM, "D"), (CIF_1OQ5, CEL, "C")):
            with self.subTest(case=structure.stem):
                expected = ligand_center(structure, ligand_label)
                pdb = self.directory / (structure.stem + ".pdb")
                gemmi.read_structure(str(structure)).write_pdb(str(pdb))
                pdb_center, pdb_poses = self.workflow(
                    pdb, structure.stem + "-pdb-author", ("--cocrystal-instance", "A:701"), ligand=ligand,
                )
                mmcif_center, _ = self.workflow(
                    structure, structure.stem + "-cif-label", ("--cocrystal-instance", ligand_label), ligand=ligand,
                )
                pdb_explicit_center, pdb_explicit_poses = self.workflow(
                    pdb, structure.stem + "-pdb-explicit", ("--center", *map(str, expected)), ligand=ligand,
                )
                self.assert_center(pdb_center, expected)
                self.assert_center(mmcif_center, expected)
                self.assert_center(pdb_explicit_center, expected)
                self.assertEqual(pdb_poses, pdb_explicit_poses)

    @unittest.skipUnless(LEGACY and Path(LEGACY).is_file(), "Set FIXED_DOCK_LEGACY_BINARY for native parity.")
    def test_well_formed_inputs_match_legacy_native_poses(self):
        for structure, ligand, label in ((CIF_3HS4, AZM, "D"), (CIF_1OQ5, CEL, "C")):
            with self.subTest(case=structure.stem):
                center = ligand_center(structure, label)
                previous = self.native(structure, structure.stem + "-legacy", ligand=ligand, center=center,
                                       engine=Path(LEGACY))
                current = self.native(structure, structure.stem + "-current", ligand=ligand, center=center)
                self.assertEqual(current, previous)


if __name__ == "__main__":
    unittest.main()
