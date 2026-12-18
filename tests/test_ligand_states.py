"""Check state mapping, failure accounting and automatic native state handling."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.run import read_ccd_block
from fixed_dock import ligand_states as states
from fixed_dock.inputs import PROTONATION_TAG, Record, prepare_record, supplied_protonation


ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))
RECEPTOR = ROOT / "benchmarks/structures/3HS4.cif"


def embedded(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=500) != 0:
        raise ValueError(smiles)
    return states.heavy(mol)


def proposals(smiles, *, ph_min, ph_max, max_variants):
    assert ph_min == ph_max == 7 and max_variants == 8
    # The parent is ethylamine. Return a protonated state in reversed order
    # and the original state to exercise both mapping and deduplication.
    return [smiles, "[NH3+:3][CH2:2][CH3:1]"]


class StateTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_renumber_and_recover_unique_missing_id(self):
        parent = embedded("CCN")
        for text in ("[NH3+:3][CH2:2][CH3:1]", "[NH3+][CH2:2][CH3:1]"):
            state = states.matched(parent, Chem.MolFromSmiles(text), "dimorphite")
            self.assertEqual(Chem.MolToSmiles(state), "CC[NH3+]")
            np.testing.assert_equal(parent.GetConformer().GetPositions(), state.GetConformer().GetPositions())

    def test_partial_map_propagates_along_chain(self):
        parent = embedded("CCCCN")
        proposal = Chem.MolFromSmiles("[NH3+]CCC[CH3:1]")
        labels, recovered = states.complete_labels(parent, proposal)
        self.assertEqual(labels, [5, 4, 3, 2, 1])
        self.assertEqual(recovered, (2, 3, 4, 5))
        state = states.matched(parent, proposal, "dimorphite")
        self.assertEqual(Chem.MolToSmiles(state), "CCCC[NH3+]")
        np.testing.assert_equal(parent.GetConformer().GetPositions(), state.GetConformer().GetPositions())

    def test_residual_symmetry_and_invalid_anchors_are_rejected(self):
        parent = embedded("CC(C)N")
        for smiles in ("C[CH:2](C)[NH3+:4]", "C[CH:2]([CH3:6])[NH3+:4]",
                       "C[CH:2]([CH3:2])[NH3+:4]", "C[CH:2]([CH3:4])[NH3+:1]"):
            with self.subTest(smiles=smiles), self.assertRaises(ValueError):
                states.matched(parent, Chem.MolFromSmiles(smiles), "dimorphite")

    def test_neutral_ring_proposal_keeps_the_bundled_ligand_geometry(self):
        # A real Dimorphite-DL 2.1.0 proposal lost the labels on three ring atoms.
        parent = states.heavy(states.read_ccd(ROOT / "benchmarks/components/JQ1.cif")[0])
        proposal = Chem.MolFromSmiles(
            "n1c2n([c:22]([CH3:1])[n:15]1)-[c:28]1[s:18][c:24]([CH3:2])[c:25]([CH3:3])[c:27]1"
            "[C:20]([c:23]1[cH:11][cH:9][c:21]([Cl:8])[cH:10][cH:12]1)=[N:14][C@H:29]2"
            "[CH2:13][C:19](=[O:7])[O:17][C:31]([CH3:4])([CH3:5])[CH3:6]"
        )
        state = states.matched(parent, proposal, "dimorphite")
        self.assertEqual(json.loads(state.GetProp("_fixed_dock_recovered")), [16, 26, 30])
        self.assertEqual(Chem.GetFormalCharge(state), 0)
        self.assertEqual(Chem.GetFormalCharge(parent), 1)
        self.assertEqual(states.skeleton(state), states.skeleton(parent))
        np.testing.assert_equal(parent.GetConformer().GetPositions(), state.GetConformer().GetPositions())
        self.assertEqual(Chem.MolToSmiles(state), "Cc1sc2c(c1C)C(c1ccc(Cl)cc1)=N[C@@H](CC(=O)OC(C)(C)C)c1nnc(C)n1-2")

    def test_representation_check_reports_charge_and_hydrogen_changes(self):
        parent = embedded("CCN")
        raw = []
        result, _, _ = states.enumerate_parent(parent, 1, self.work, 7., 8, {"dimorphite": proposals},
                                                raw_dimorphite=raw)
        self.assertIsNone(states.representation_check(parent, result, raw, proposals, 7., 8))
        difference = states.representation_check(parent, result, raw, lambda *a, **kw: ["CCN"], 7., 8)
        self.assertEqual(difference["provider"], "charge_or_hydrogen_set")
        self.assertEqual(difference["conversion"], "equal")
        self.assertEqual(difference["labelled_only_smiles"], ["CC[NH3+]"])
        difference = states.representation_check(parent, result[:1], raw, proposals, 7., 8)
        self.assertEqual(difference["provider"], "equal")
        self.assertEqual(difference["conversion"], "charge_or_hydrogen_set")
        self.assertEqual(difference["unsaved_smiles"], ["CC[NH3+]"])
        for broken in ([], ["bad!"]):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                states.representation_check(parent, result, raw, lambda *a, **kw: broken, 7., 8)
        with self.assertRaises(ValueError):
            states.representation_check(parent, result, [], proposals, 7., 8)

    def test_difference_type_separates_stereo_and_graph_changes(self):
        self.assertEqual(states.difference_type({"CCO"}, {"CCO"}), "equal")
        self.assertEqual(states.difference_type({"C[C@H](N)O"}, {"C[C@@H](N)O"}), "stereo_only")
        self.assertEqual(states.difference_type({"CCO"}, {"COC"}), "other_graph_difference")
        self.assertEqual(states.difference_type({"CCO"}, {"CC=O"}), "charge_or_hydrogen_set")
        with self.assertRaises(ValueError):
            states.difference_type({"CCO"}, {"invalid!"})

    def test_reject_ambiguity_or_changed_skeleton(self):
        parent = embedded("CCN")
        for text in ("CC[NH3+]", "[CH3:1][CH2:1][NH3+:3]", "[CH3:1][NH2+:3][CH3:2]",
                     "[CH3:1][CH2:2][OH:3]", "[CH3:1][CH3:2]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                states.matched(parent, Chem.MolFromSmiles(text), "dimorphite")
        with self.assertRaises(ValueError):
            states.heavy(Chem.MolFromSmiles("[2H]CCN"))

    def test_babel_coordinate_check(self):
        parent = embedded("CCN")
        moved = Chem.Mol(parent)
        moved.GetConformer().SetAtomPosition(0, (20., 30., 40.))
        with self.assertRaisesRegex(ValueError, "moved"):
            states.matched(parent, moved, "obabel")

    def test_parent_control_and_error_rows(self):
        args = SimpleNamespace(out_dir=self.work / "out", ligand=[], smiles=["CCN", "[Na+].[Cl-]", "CCN"],
                               ph=7., max_variants=8, regenerate_3d=False)
        with patch.object(states, "providers_for", return_value=({"dimorphite": proposals}, {})):
            self.assertEqual(states.run(args), 1)
        with (args.out_dir / "states.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([r["parent"] for r in rows], ["1", "1", "3", "3"])
        self.assertEqual(rows[0]["methods"], "input,dimorphite")
        self.assertEqual(rows[1]["charge"], "1")
        with (args.out_dir / "parents.tsv").open() as f:
            parents = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(parents), 3)
        self.assertTrue(parents[1]["errors"])
        report = json.loads((args.out_dir / "summary.json").read_text())
        cif = args.out_dir / "states.cif"
        self.assertEqual(report["states_sha256"], hashlib.sha256(cif.read_bytes()).hexdigest())
        self.assertEqual(report["parents_with_errors"], 1)
        self.assertEqual(report["multiple_states"], 2)
        doc = gemmi.cif.read_file(str(cif))
        self.assertEqual([block.name for block in doc], [row["block"] for row in rows])
        for block in doc:
            self.assertTrue(supplied_protonation(Record(block.name, block)))
        a, b = [states.heavy(read_ccd_block(doc[i])[0]) for i in (0, 1)]
        np.testing.assert_equal(a.GetConformer().GetPositions(), b.GetConformer().GetPositions())
        with self.assertRaises(FileExistsError), patch.object(states, "providers_for", return_value=({}, {})):
            states.run(args)

    def test_failed_provider_keeps_control(self):
        with patch.object(states, "babel", side_effect=ValueError("no converted molecule")):
            result, _, errors = states.enumerate_parent(embedded("CCN"), 1, self.work, 7., 8, {"obabel": "unused"})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["methods"], ["input"])
        self.assertIn("no converted molecule", errors[0])

    def test_regeneration_does_not_discard_deuterium(self):
        doc = gemmi.cif.read_string(states.block_for(embedded("CCN"), self.work, "mine"))
        symbols = doc.sole_block().find_loop("_chem_comp_atom.type_symbol")
        symbols[list(symbols).index("H")] = "D"
        source = self.work / "labelled.cif"
        doc.write_file(str(source))
        args = SimpleNamespace(out_dir=self.work / "out", ligand=[source], smiles=[],
                               ph=7., max_variants=8, regenerate_3d=True)
        with patch.object(states, "providers_for", return_value=({}, {})):
            self.assertEqual(states.run(args), 1)
        self.assertIn("isotope", (args.out_dir / "parents.tsv").read_text())
        self.assertEqual((args.out_dir / "states.cif").read_text(), "")

    def test_override_regeneration_and_invalid_tags(self):
        block = gemmi.cif.read_string(states.block_for(embedded("CCN"), self.work, "mine")).sole_block()
        record = Record(block.name, block)
        for mode, regenerate, expected in [("infer", False, False), ("auto", True, True), ("supplied", False, True)]:
            path, _ = prepare_record(record, self.work, 2, regenerate, mode)
            doc = gemmi.cif.read_file(str(path))
            self.assertEqual(supplied_protonation(Record("", doc.sole_block())), expected)
        block.set_pair(PROTONATION_TAG, "unknown")
        with self.assertRaisesRegex(ValueError, "protonation"):
            prepare_record(record, self.work, 3, False)
        block.set_pair(PROTONATION_TAG, "supplied")
        block.find_loop("_chem_comp_atom.charge")[0] = "?"
        with self.assertRaisesRegex(ValueError, "formal charge"):
            prepare_record(record, self.work, 3, False)

    def test_ccd_coordinate_uncertainty_and_nonfinite_values(self):
        doc = gemmi.cif.read_string(states.block_for(embedded("CCO"), self.work, "alcohol"))
        block = doc.sole_block()
        column = block.find_loop("_chem_comp_atom.pdbx_model_Cartn_x_ideal")
        x = float(column[0])
        column[0] += "(2)"
        path, _ = prepare_record(Record("alcohol", block), self.work, 1, False)
        converted = gemmi.cif.read_file(str(path)).sole_block()
        self.assertEqual(float(converted.find_loop(column.tag)[0]), x)
        for value in ("nan", "?", "1.20garbage"):
            column[0] = value
            with self.assertRaisesRegex(ValueError, "coordinate"):
                prepare_record(Record("alcohol", block), self.work, 2, False)

    def test_incomplete_supplied_ccd(self):
        from benchmarks.ligand_preparation import write_ccd

        for i, text in enumerate(("CCO", "CCN", "CC[NH3+]"), 1):
            path = write_ccd(embedded(text), self.work, i)
            doc = gemmi.cif.read_file(str(path))
            block = doc.sole_block()
            block.set_pair(PROTONATION_TAG, "supplied")
            with self.assertRaisesRegex(ValueError, "explicit bonded hydrogens"):
                prepare_record(Record("missing", block), self.work, 200, False)
            if ENGINE.is_file():
                doc.write_file(str(path))
                proc = subprocess.run([str(ENGINE.resolve()), "--receptor", str(RECEPTOR),
                                       "--chain", "A", "--ligand", str(path), "--threads", "1",
                                       "--center", "-5.4", "3.1", "15", "--size", "8", "8", "8",
                                       "--starts", "6", "--out", str(self.work / "invalid.cif")],
                                      capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0, text)
                self.assertIn("explicit bonded hydrogens", proc.stderr)

    @skipUnless(ENGINE.is_file(), "Build the native engine")
    def test_native_single_list_batch_and_python(self):
        parent = embedded("CCN")
        result, _, errors = states.enumerate_parent(parent, 1, self.work, 7., 8, {"dimorphite": proposals})
        self.assertFalse(errors)
        paths = []
        for state in result:
            path = self.work / (state["block"] + ".cif")
            path.write_text(state["cif"])
            paths.append(str(path))
        library = self.work / "both.cif"
        library.write_text("\n".join(s["cif"] for s in result))
        listing = self.work / "paths.txt"
        listing.write_text("\n".join(paths) + "\n")
        doc = gemmi.cif.read_file(str(RECEPTOR)).sole_block()
        coords = [[float(r.str(i)) for i in (1, 2, 3)] for r in doc.find(
            "_atom_site.", ["label_asym_id", "Cartn_x", "Cartn_y", "Cartn_z"]) if r.str(0) == "D"]
        center = [str(x) for x in np.mean(coords, axis=0)]
        common = ["--receptor", str(RECEPTOR), "--center", *center, "--size", "20", "20", "20",
                  "--threads", "1", "--modes", "3", "--starts", "12"]

        def run(*args):
            output = subprocess.run([str(ENGINE.resolve()), *common, "--scores-out", "-", *args],
                                    text=True, capture_output=True, check=True)
            return [float(row["score"]) for row in csv.DictReader(output.stdout.splitlines(), delimiter="\t")]

        explicit = run("--ligand-batch", str(library), "--ligand-protonation", "supplied")
        self.assertEqual(explicit, run("--ligand-list", str(listing)))
        self.assertEqual(explicit, run("--ligand", paths[0], "--ligand", paths[1]))
        self.assertNotEqual(explicit[0], explicit[1])
        inferred = run("--ligand-batch", str(library), "--ligand-protonation", "infer")
        self.assertEqual(inferred[0], inferred[1])
        out = self.work / "poses"
        subprocess.run([sys.executable, "-B", "-m", "fixed_dock", "--native", str(ENGINE.resolve()),
                        *common, "--ligand", str(library), "--out-dir", str(out)],
                       text=True, capture_output=True, check=True, cwd=ROOT)
        with (out / "scores.tsv").open() as stream:
            self.assertEqual([float(r["score"]) for r in csv.DictReader(stream, delimiter="\t")], explicit)
        self.assertTrue(json.loads((out / "run.json").read_text())["tagged_inputs"])


if __name__ == "__main__":
    main()
