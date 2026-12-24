"""Lightweight input-layout and frozen-denominator checks for archive diagnostics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from . import archive_oracle_layout as layout
from .score_raw_joint_oracle import summarize


class FakeEvaluator:
    def __init__(self, protein):
        self.protein = protein
        self.members = None

    def load_ref(self, archive, request, work):
        self.members = request["members"]
        protein = work / "protein.pdb"
        protein.write_bytes(self.protein)
        return {"protein": protein}


class ArchiveLayoutTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.key = "TEST_LIG"
        self.input = self.root / "prepared/posex/inputs" / self.key
        self.input.mkdir(parents=True)
        (self.input / "protein.pdb").write_bytes(b"synthetic protein")
        (self.input / "query.sdf").write_bytes(b"synthetic query")
        self.candidates = self.root / "candidates.json"
        self.candidates.write_text(json.dumps([dict(key=self.key, cohort="human", members={
            "references": "official/reference-ligands.sdf", "reference_protein": "official/reference.pdb",
            "protein": "official/receptor.pdb"})]))
        self.args = SimpleNamespace(extension=True, panels=None, posex=False, extension_prepared_root=self.root / "prepared",
                                    extension_inputs=[], extension_answers=[], answers_root=self.root / "answers",
                                    allowed_root=self.root / "allowed", posex_archive=self.root / "posex_set.zip",
                                    posex_candidates_file=self.candidates, posex_frozen=self.root / "legacy")
        self.row = dict(panel="posex-human", source_panel="posex", key=self.key, status="included")

    def test_registered_extension_member_and_receptor_identity(self):
        self.assertEqual(layout.selected_panels(self.args, ("astex",)), set(layout.EXTENSION_PANELS))
        layout.configure_extension(self.args, {"posex-human"}, [self.row], verify_archive=False)
        self.assertEqual(layout.receptor_path(self.args, "posex-human", self.key), self.input / "protein.pdb")
        work = self.root / "work"
        work.mkdir()
        evaluator = FakeEvaluator(b"synthetic protein")
        files = layout.load_posex_reference(evaluator, None, "posex-human", self.key, work, self.args)
        self.assertEqual(evaluator.members["ligands"], "official/reference-ligands.sdf")
        self.assertEqual(files["predicted"], work / "predicted.sdf")
        evaluator.protein = b"changed"
        with self.assertRaisesRegex(ValueError, "differs from pinned"):
            layout.load_posex_reference(evaluator, None, "posex-human", self.key, work, self.args)

    def test_validate_frozen_query_and_receptor_digests(self):
        layout.configure_extension(self.args, {"posex-human"}, [self.row], verify_archive=False)
        allowed = self.args.allowed_root / "posex-human" / self.key
        allowed.mkdir(parents=True)
        for name in ("ligand.cif", "poses.sdf"):
            (allowed / name).write_text("synthetic allowed input")
        self.row["prepared_sha256"] = {name: layout.digest(allowed / name) for name in ("ligand.cif", "poses.sdf")}
        self.row["source_sha256"] = {name: layout.digest(self.input / name) for name in ("protein.pdb", "query.sdf")}
        layout.validate_extension_input(self.args, self.row)
        (allowed / "poses.sdf").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed research query"):
            layout.validate_extension_input(self.args, self.row)

    def test_posex_prediction_restores_original_query_graph(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from benchmarks.cpu.frontier.posex_mapping import posex_query_graph

        query = Chem.MolFromSmiles("CC(=O)N")
        AllChem.Compute2DCoords(query)
        Chem.MolToMolFile(query, str(self.input / "query.sdf"))
        # The research graph's atom order and bond representation can differ.
        prediction = Chem.RenumberAtoms(query, [3, 2, 1, 0])
        prediction.GetConformer().SetAtomPosition(0, (12.0, 2.0, 1.0))
        path = self.root / "prediction.sdf"
        Chem.MolToMolFile(prediction, str(path))
        reference = posex_query_graph(self.input / "query.sdf", path)
        layout.configure_extension(self.args, {"posex-human"}, [self.row], verify_archive=False)
        layout.normalize_posex_prediction(self.args, "posex-human", self.key, path)
        actual = Chem.SDMolSupplier(str(path))[0]
        self.assertEqual(Chem.MolToSmiles(actual), Chem.MolToSmiles(query))
        self.assertEqual(actual.GetConformer().GetPositions().tolist(), reference.GetConformer().GetPositions().tolist())

    def test_original_posex_reference_uses_legacy_receptor(self):
        args = SimpleNamespace(extension=False, panels=None, posex=True, posex_frozen=self.root / "legacy")
        self.assertEqual(layout.selected_panels(args, ("astex",)), {"astex", "posex"})
        folder = args.posex_frozen / self.key
        folder.mkdir(parents=True)
        (folder / (self.key + "_model_protein.pdb")).write_bytes(b"original legacy receptor")
        work = self.root / "work"
        work.mkdir()
        evaluator = FakeEvaluator(b"archive receptor")
        files = layout.load_posex_reference(evaluator, None, "posex", self.key, work, args)
        self.assertTrue(evaluator.members["ligands"].endswith(self.key + "_ligands.sdf"))
        self.assertEqual(files["protein"].read_bytes(), b"original legacy receptor")

    def test_unavailable_preparation_retains_denominator(self):
        unavailable = dict(panel="wierbowski", key="failed", status="preparation_failed")
        self.assertTrue(layout.unavailable_extension(self.args, unavailable))
        folder = self.root / "out/wierbowski/failed"
        folder.mkdir(parents=True)
        (folder / "joint-coverage.json").write_text(json.dumps(dict(status=1, preparation_failed=True)))
        rows = [unavailable, dict(panel="wierbowski", key="pending", status="included")]
        report = summarize(self.root / "out", rows)["wierbowski"]
        self.assertEqual((report["cases"], report["preparation_failures"]), (2, 1))
        self.assertEqual(report["stages"]["full"]["coverage_lower_bound"], 0)
        self.assertEqual(report["stages"]["full"]["unresolved"], 2)

    def test_reject_wrong_posex_cohort(self):
        self.row["panel"] = "posex-nonhuman"
        with self.assertRaisesRegex(ValueError, "identity differs"):
            layout.configure_extension(self.args, {"posex-nonhuman"}, [self.row], verify_archive=False)

    def test_override_nonposex_paths(self):
        inputs = self.root / "verifier-inputs"
        inputs.mkdir()
        self.args.extension_inputs = [f"tide={inputs}"]
        self.args.extension_answers = [f"tide={self.root / 'verifier-answers'}"]
        row = dict(panel="tide", source_panel="tide", key=self.key, status="included")
        layout.configure_extension(self.args, {"tide"}, [row])
        self.assertEqual(layout.receptor_path(self.args, "tide", self.key), inputs / self.key / "protein.pdb")
        self.assertEqual(layout.truth_path(self.args, "tide", self.key), self.root / "verifier-answers" / self.key / "truth.sdf")


if __name__ == "__main__":
    unittest.main()
