"""Synthetic checks for the extension inference adapter and scoring bridge."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.cpu.frontier.evaluate_pareto import Settings, run, save_pool, condition_query
from benchmarks.cpu.frontier.export_extension import convert
from benchmarks.cpu.frontier.prepare_extension import prepare_one, read_roster
from benchmarks.cpu.frontier.posex_mapping import posex_query_graph
from docking.site import site_box, site_coordinates


PDB = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.400   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       2.000   2.400   0.000  1.00 20.00           O
END
"""


def make_mol(smiles, path):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=17):
        raise ValueError("Synthetic conformer failed")
    Chem.MolToMolFile(Chem.RemoveHs(mol), str(path))


class ExtensionAdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.frozen = self.directory / "frozen"
        self.source = self.frozen / "inputs/case1"
        self.source.mkdir(parents=True)
        (self.frozen / "roster.csv").write_text("target,status,cohort,group\ncase1,included,human,g1\ncase2,failed,nonhuman,g2\n")
        (self.source / "protein.pdb").write_text(PDB)
        make_mol("CCO", self.source / "query.sdf")
        make_mol("CCN", self.source / "site.sdf")
        (self.source / "box.json").write_text(json.dumps(site_box(self.source / "site.sdf")))
        self.research = self.directory / "research"
        self.research.mkdir()
        self.cases = list(read_roster("posex", self.frozen))

    def preparation(self):
        a = prepare_one((self.cases[0], self.source, self.research))
        b = prepare_one((self.cases[1], self.frozen / "inputs/case2", self.research))
        return a, b

    def test_exact_preparation_and_failed_roster(self):
        a, b = self.preparation()
        self.assertEqual(a["status"], "included")
        self.assertEqual(a["panel"], "posex-human")
        self.assertEqual(b["status"], "preparation_failed")
        self.assertEqual(b["panel"], "posex-nonhuman")
        self.assertEqual((a["center"], a["size"]), site_box(self.source / "site.sdf"))
        allowed = self.research / "allowed/posex-human/case1"
        self.assertEqual(set(a["prepared_sha256"]), {"receptor.cif", "ligand.cif", "poses.sdf", "marker.npz"})
        points, elements = site_coordinates(self.source / "site.sdf", with_elements=True)
        with np.load(allowed / "marker.npz") as marker:
            np.testing.assert_array_equal(marker["points"], points)
            np.testing.assert_array_equal(marker["elements"], elements)
        mol = Chem.SDMolSupplier(str(allowed / "poses.sdf"))[0]
        self.assertEqual(Chem.MolToSmiles(mol), "CCO")
        self.assertEqual(prepare_one((self.cases[0], self.source, self.research)), a)

    def test_selected_pose_bridge_and_failed_research_receipt(self):
        a, b = self.preparation()
        results = self.directory / "results"
        settings = Settings(self.research, Path("unused"), Path("unused"), Path("unused"), None, (),
                            results, "full", False, 9, None)
        run((b, settings))
        directory = results / "posex-human/case1"
        directory.mkdir(parents=True)
        selected = self.research / "allowed/posex-human/case1/poses.sdf"
        (directory / "accurate-fender.sdf").write_bytes(selected.read_bytes())
        (directory / "result.json").write_text(json.dumps(dict(status=0, cpu="Synthetic CPU", ranker="braid",
            profiles={"accurate": dict(rank=2, stage_sum_seconds=1.2, ready_wall_seconds=1.5)})))
        output = self.directory / "converted"
        convert(a, results, output, "accurate", "test-experiment", True, "test", None)
        convert(b, results, output, "accurate", "test-experiment", True, "test", None)
        self.assertEqual((output / "runs/case1/research-trim/out.sdf").read_bytes(), selected.read_bytes())
        receipt = json.loads((output / "runs/case1/research-trim/result.json").read_text())
        self.assertEqual((receipt["seconds"], receipt["rank"], receipt["research_ranker"]), (1.2, 2, "braid"))
        self.assertEqual(receipt["research_profile"], "test-experiment")
        self.assertAlmostEqual(receipt["end_to_end_seconds"], 1.2 + a["preparation_seconds"])
        scored = posex_query_graph(self.source / "query.sdf", output / "runs/case1/research-trim/out.sdf")
        self.assertEqual(Chem.MolToSmiles(scored), "CCO")
        failed = json.loads((output / "runs/case2/research-trim/result.json").read_text())
        self.assertEqual((failed["status"], failed["stage"], failed["seconds"]), (125, "preparation", None))

    def test_conditioning_isolation_and_timeout(self):
        a, _ = self.preparation()
        allowed = self.research / "allowed" / a["panel"] / a["key"]
        ligand = allowed / "ligand.cif"
        with np.load(allowed / "marker.npz") as marker:
            points, elements = marker["points"], marker["elements"]
        original = ligand.read_bytes()
        for method in ("weft", "loom"):
            direct, bounded = self.directory / f"{method}-direct.cif", self.directory / f"{method}-bounded.cif"
            expected = condition_query(method, ligand, direct, points, elements)
            actual = condition_query(method, ligand, bounded, points, elements, 30)
            self.assertEqual(actual, expected)
            self.assertEqual(bounded.read_bytes(), direct.read_bytes())
            self.assertIsNone(condition_query(method, ligand, bounded, points, elements, 0.001))
            self.assertFalse(bounded.exists())
            self.assertEqual(ligand.read_bytes(), original)

    def test_existing_raw_pool_cannot_change(self):
        root = self.directory / "raw"
        pool = {"poses_A": np.ones((2, 3, 3))}
        checksum = save_pool(root, "posex-human", "case1", pool)
        self.assertEqual(save_pool(root, "posex-human", "case1", pool), checksum)
        with self.assertRaisesRegex(ValueError, "differs"):
            save_pool(root, "posex-human", "case1", {"poses_A": np.zeros((2, 3, 3))})


if __name__ == "__main__":
    unittest.main()
