"""Exercise the shipped CPU commands without opening any evaluation data."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rdkit import Chem

from test_tributary import _rill, sample
from research.tributary import kit
from research.tributary.validation import runner


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "docking/tributary/models"
REPORTS = ROOT / "research/tributary/evidence"


class BoundaryTests(unittest.TestCase):
    def test_generation_never_asks_for_the_target(self):
        class Unlabeled:
            def read(self, case, field):
                if field not in ("protein.pdb", "query.sdf", "box.json"):
                    raise AssertionError("Access to a target")
                return (case, field)

        training = kit.Training.__new__(kit.Training)
        training.data = Unlabeled()
        self.assertEqual(
            training.inputs("example"),
            (
                ("example", "protein.pdb"),
                ("example", "query.sdf"),
                ("example", "box.json"),
            ),
        )

    def test_inference_rejects_any_other_files_or_packet_version(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for k in runner.PACKET:
                (p / k).write_bytes(b"synthetic")
            fake = {k: runner.sha(p / k) for k in runner.PACKET}
            with self.assertRaises(ValueError):
                runner.verify(p)
            with patch.object(runner, "PACKET", fake):
                runner.verify(p)
                (p / "truth.sdf").touch()
                with self.assertRaises(ValueError):
                    runner.verify(p)
                (p / "truth.sdf").unlink()
                (p / "reader.py").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    runner.verify(p)

    @unittest.skipIf(_rill is None, "Build the Rill kernel for ablation tests")
    def test_ablations_and_nested_subsamples(self):
        from research.tributary.mechanisms import components, subsamples
        from types import SimpleNamespace

        d = components()
        self.assertEqual(len(d["full"]), 628)
        for n in ("box", "atoms", "pairs", "depth", "internal", "contacts", "energies"):
            keep, excluded = (set(d[k + n]) for k in ("only_", "drop_"))
            self.assertFalse(keep & excluded)
            self.assertEqual(keep | excluded, set(d["full"]))
        items = [
            SimpleNamespace(
                key=str(i), group=str(i // 4), task=("cross", "redock")[i % 2]
            )
            for i in range(32)
        ]
        rows = {i.key: {"source": "pdb"} for i in items}
        host = SimpleNamespace(data=SimpleNamespace(rows=rows))
        results = {
            k: {i.key for i in subset} for k, subset in subsamples(host, items, 2)
        }
        for i in range(3):
            small, medium, large = (
                results[f"groups_{v}_seed_{i}"] for v in (25, 50, 75)
            )
            self.assertTrue(small < medium < large <= rows.keys())
            for group in range(8):
                self.assertIn(
                    len(small & {str(group * 4 + k) for k in range(4)}), (0, 4)
                )


@unittest.skipUnless(
    _rill is not None and (MODELS / "recipe.json").is_file(),
    "Build Rill and install the full training fit first",
)
class WorkflowTests(unittest.TestCase):
    def test_training_record_and_model_lineage(self):
        from docking.tributary.engine import Engine
        from research.tributary.validation.freeze import FILES

        recipe = kit.load(MODELS / "recipe.json")
        t = kit.load(REPORTS / "training.json")
        data = t["training"]["data"]
        self.assertEqual(t["role"], "train")
        self.assertEqual(t["candidate"], recipe["candidate"])
        self.assertEqual(t["training"]["settings"], recipe["search"])
        self.assertEqual(recipe["provenance"]["files"], data["files"])
        self.assertEqual(set(data["files"]), set(kit.PINNED))
        self.assertEqual(data["cases"], 4469)
        self.assertEqual(recipe["provenance"]["fit_ids"], data["train_ids_sha256"])
        self.assertEqual([row["purge"] for row in data["folds"]], [2, 36, 7, 11, 24])
        self.assertEqual(t["rank_coefficients"] + t["motion_coefficients"], 934)
        self.assertEqual(t["tree"]["trees"], 256)
        self.assertFalse(any("benchmarks" in f or f.endswith(".zip") for f in FILES))
        for name in runner.MODELS:
            engine = Engine(name)
            self.assertEqual(engine.candidate, t["candidate"])

    def test_commands_from_outside_the_checkout(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, data in zip(
                ("protein.pdb", "query.sdf", "box.json"), sample(), strict=True
            ):
                (d / name).write_bytes(data)
            for name in runner.MODELS:
                with self.subTest(name=name):
                    run = subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            "-B",
                            str(ROOT / "bin/docking"),
                            name,
                            "--poses",
                            "3",
                            "--explain",
                            name + ".json",
                            "protein.pdb",
                            "query.sdf",
                            "box.json",
                            name + ".sdf",
                        ],
                        cwd=d,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    records = list(
                        Chem.ForwardSDMolSupplier(
                            BytesIO((d / (name + ".sdf")).read_bytes())
                        )
                    )
                    detail = json.loads((d / (name + ".json")).read_bytes())
                    self.assertTrue(1 <= len(records) <= 3)
                    self.assertEqual(len(records), len(detail["poses"]))
                    self.assertEqual(detail["search"]["seed"], 17)
                    self.assertEqual(detail["attempts"], 768)
                    self.assertEqual(detail["engine"], name)
                    for rank, mol in enumerate(records, 1):
                        self.assertEqual(mol.GetProp("engine"), name)
                        self.assertEqual(mol.GetIntProp("rank"), rank)
                        self.assertEqual(
                            Chem.MolToSmiles(mol),
                            Chem.MolToSmiles(Chem.MolFromSmiles("COCCC")),
                        )
                    if name != "rill":
                        self.assertAlmostEqual(
                            sum(detail["linear_terms"].values()),
                            detail["linear_score"],
                            places=6,
                        )

    def test_reused_engine_has_no_cross_case_memory(self):
        from docking.tributary.engine import Engine

        engine = Engine("canopy")
        p = sample()
        first = engine.predict(*p)
        engine.predict(p[0], p[1], b"[[1.2,-1,0],[15,14,15]]")
        final = engine.predict(*p)
        self.assertEqual(first, final)


if __name__ == "__main__":
    unittest.main()
