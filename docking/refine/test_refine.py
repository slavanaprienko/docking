"""Numerical invariants and end-to-end checks for the optional pose refiner."""

import contextlib
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gemmi
import numpy as np
from rdkit import Chem

from . import __main__ as cli
from .prediction import candidates, cover, refine, validate


def synthetic(count=4):
    geometry = np.arange(count * 9, dtype=np.float32).reshape(count, 3, 3) * .1
    order = np.arange(min(count, 24))
    score = np.arange(count, dtype=np.float32)
    return dict(poses_A=geometry, ccd_names=np.array(["C1", "C2", "O1"]),
                native_energy=score, evidence=score, preference=-score,
                baseline_indices=order, ranked_indices=order[::-1])


class ArchiveTests(unittest.TestCase):
    def test_small_pool_retains_its_ranking(self):
        data = synthetic()
        saved = data["poses_A"].copy()
        result = refine(None, None, data, ".", None, modes=3)
        np.testing.assert_array_equal(data["poses_A"], saved)
        np.testing.assert_array_equal(result.indices, [3, 2, 1])
        np.testing.assert_array_equal(result.xyz, saved[result.indices])
        np.testing.assert_array_equal(result.input_xyz, result.xyz)
        np.testing.assert_array_equal(result.input_energy, [3, 2, 1])
        self.assertEqual(result.diagnostics["fallback"], "fewer_than_24_modes")
        self.assertEqual(result.diagnostics["displacement_A"], [0., 0., 0.])

    def test_invalid_arrays_fail_before_reading_weights(self):
        data = synthetic()
        for field, value in (("poses_A", np.zeros((2, 3, 2))),
                             ("evidence", np.array([0., np.inf, 2., 3.])),
                             ("ccd_names", ["C1", "C1", "O1"]),
                             ("ccd_names", ["C1", "C2", " O1"]),
                             ("native_energy", np.array([])),
                             ("ranked_indices", [2, 2]),
                             ("baseline_indices", [-1, 1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(data, **{field: value}))
        with self.assertRaises(ValueError):
            validate({})
        for options in (dict(modes=0), dict(modes=10), dict(modes=True), dict(move=False, rerank=False)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                refine(None, None, data, ".", None, **options)

    def test_fixed_candidate_membership_and_invalid_sizes(self):
        data = synthetic(760)
        idx = candidates(data["evidence"], data["preference"])
        np.testing.assert_array_equal(idx, np.r_[0:128, 512:760])
        for n in (23, 377):
            with self.assertRaises(ValueError):
                cover(None, data["poses_A"][:n], data["evidence"][None, :n], data["preference"][None, :n])

    def test_bad_cli_arguments_do_not_create_output(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "failed"
            for options in (["--seed", "-1"], ["--timeout", "inf"], ["--pocket-rank", "3"],
                            ["--modes", "10"], ["--site-manifest", "other.json"]):
                args = ["refine", "--receptor", "missing.cif", "--center", "0", "0", "0", "--smiles", "CCO",
                        "--out-dir", str(out), *options]
                with self.subTest(options=options), patch.object(sys, "argv", args):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                        cli.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertFalse(out.exists())


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(os.environ.get("DOCKING_TEST_ARCHIVE", ROOT / "build/docking-pose-archive"))


@unittest.skipUnless(ARCHIVE.is_file(), "Build the optional pose archive and refinement library")
class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.native = cli.native_path(None, ARCHIVE.resolve())
        except ValueError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def run_cli(self, out, *extra):
        args = ["refine", "--out-dir", str(out), "--archive-binary", str(ARCHIVE),
                "--refinement-library", str(self.native), *extra]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            return cli.main()

    def test_mixed_batch_preserves_records_and_coordinate_provenance(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "mixed"
            code = self.run_cli(out, "--receptor", str(ROOT / "benchmarks/structures/3MXF.cif"),
                                "--chain", "A", "--cocrystal-instance", "B", "--smiles", "CCO",
                                "--smiles", "bad!", "--smiles", "CC(C)O", "--modes", "3")
            self.assertEqual(code, 1)
            report = json.loads((out / "run.json").read_text())
            self.assertEqual([report["docked"], report["requested"]], [2, 3])
            self.assertTrue(report["rosette"] and report["quay"] and report["fender"] and report["site_extra"])
            self.assertEqual(report["site_search"], 1.6)
            self.assertEqual(report["site_field_sha256"], sha256((out / "prepared/site-field.txt").read_bytes()).hexdigest())
            with (out / "scores.tsv").open(newline="") as stream:
                table = list(csv.DictReader(stream, delimiter="\t"))
            ranking = [json.loads(line) for line in (out / "ranking.jsonl").read_text().splitlines()]
            self.assertEqual([r["status"] for r in ranking], ["docked", "preparation_failed", "docked"])
            self.assertEqual(ranking[1]["error"], table[1]["error"])
            self.assertFalse(table[1]["pose_file"])
            for row, info in zip(table, ranking, strict=True):
                self.assertEqual(int(row["index"]), info["index"])
                self.assertEqual(row["status"], info["status"])
                if row["status"] != "docked":
                    continue
                self.assertEqual(len(info["fender"]), 3)
                self.assertEqual(row["score"], "")
                self.assertAlmostEqual(float(row["input_native_score"]), info["original_energy"][0], places=5)
                saved = {}
                for field, stage in (("baseline_", "baseline"), ("input_", "selected"), ("", "adjusted")):
                    path = out / row[field + "pose_file"]
                    self.assertEqual(sha256(path.read_bytes()).hexdigest(), info[field + "pose_sha256"])
                    block = gemmi.cif.read_file(str(path)).sole_block()
                    self.assertEqual(block.find_value("_docking_refinement.stage"), stage)
                    molecules = list(Chem.SDMolSupplier(str(path.with_suffix(".sdf"))))
                    expected = info["original_order"][:3] if stage == "baseline" else info["selected"]
                    self.assertEqual([int(m.GetProp("docking_candidate_index")) for m in molecules], expected)
                    self.assertTrue(all(m.GetProp("docking_stage") == stage for m in molecules))
                    saved[stage] = np.stack([m.GetConformer().GetPositions() for m in molecules])
                movement = np.square(saved["selected"] - saved["adjusted"]).sum(-1).mean(-1)**.5
                np.testing.assert_allclose(movement, info["displacement_A"], rtol=0., atol=2e-4)
                self.assertLessEqual(max(movement), .8502)

    def test_wide_box_and_optional_repair(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "wide"
            code = self.run_cli(out, "--receptor", str(ROOT / "benchmarks/structures/3MXF.cif"),
                                "--chain", "A", "--cocrystal-instance", "B", "--box-only",
                                "--ligand", str(ROOT / "benchmarks/components/AZM.cif"),
                                "--wide-rank", "--no-fender", "--search-budget", "quarter")
            self.assertEqual(code, 0)
            report = json.loads((out / "run.json").read_text())
            self.assertFalse(report["rosette"] or report["quay"] or report["fender"] or report["site_extra"])
            self.assertTrue(report["wide_rank"])
            info = json.loads((out / "ranking.jsonl").read_text())
            self.assertEqual(info["rescored_candidates"], info["pool_size"])
            self.assertNotIn("fender", info)

    def test_manifest_and_all_preparation_failures(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "empty"
            manifest = Path(tmp) / "site.json"
            manifest.write_text(json.dumps(dict(receptor=str(ROOT / "benchmarks/structures/3MXF.cif"),
                                                docking_chain="A", center=[28.75, 15.83, -2.34])))
            code = self.run_cli(out, "--site-manifest", str(manifest), "--smiles", "bad!")
            self.assertEqual(code, 1)
            self.assertEqual(json.loads((out / "run.json").read_text())["docked"], 0)
            self.assertEqual(json.loads((out / "ranking.jsonl").read_text())["status"], "preparation_failed")
            self.assertEqual(list((out / "poses").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
