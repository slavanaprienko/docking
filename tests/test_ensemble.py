"""Check pose voting, receptor pairing, and the saved-run CLI."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import gemmi
import numpy as np
from rdkit import Chem

from fixed_dock.ensemble import combine, select
from fixed_dock.interactions import load_rows, poses
from fixed_dock.templates import digest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))


class EnsembleTest(TestCase):
    def test_consensus_and_diversity(self):
        def group(values):
            return np.array([[[x, 0., 0.]] for x in values])

        runs = [group([0., 8., 12.]), group([8.1, 16., 20.])]
        self.assertEqual(select(runs, 3, "consensus")[0], (1, 0))
        self.assertEqual(select(runs, 3, "roundrobin"), [(0, 0), (1, 0), (1, 1)])
        self.assertEqual(select([[], runs[1]], 2, "consensus"), [(1, 0), (1, 1)])
        self.assertEqual(select([[], []], 9, "consensus"), [])
        self.assertEqual(set(select([group([1., 1.]), group([1.])], 5, "consensus")),
                         {(0, 0), (0, 1), (1, 0)})
        with self.assertRaisesRegex(ValueError, "finite"):
            select([group([float("nan")]), group([0.])], 1, "consensus")
        with self.assertRaisesRegex(ValueError, "finite"):
            select([[], group([float("inf")])], 1, "consensus")

    @skipUnless(ENGINE.is_file(), "Build fixed-dock to run the source-frame check")
    def test_source_receptors_and_coordinates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "first", root / "second"]
            targets = [("benchmarks/structures/3HS4.cif", "D"),
                       ("benchmarks/astex/structures/1OQ5.cif", "C")]
            for path, (receptor, chain) in zip(paths, targets, strict=True):
                cmd = [sys.executable, "-m", "fixed_dock", "--native", str(ENGINE), "--receptor",
                       receptor, "--chain", "A", "--cocrystal-instance", chain, "--keep-prepared",
                       "--ligand", "benchmarks/components/AZM.cif", "--out-dir", str(path),
                       "--modes", "3", "--starts", "12", "--threads", "1"]
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            out = root / "selected"
            cmd = [sys.executable, "-m", "fixed_dock.ensemble", "--run", str(paths[0]),
                   "--run", str(paths[1]), "--out-dir", str(out), "--modes", "6"]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            info = json.loads((out / "ensemble.json").read_text())
            self.assertEqual(info["ranked"], 1)
            self.assertLess(info["sources"][1]["to_first"]["ca_rmsd_A"], 1.)
            with (out / "ensemble.tsv").open(newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual({r["source"] for r in rows}, {"1", "2"})
            reader = Chem.SDMolSupplier(str(out / "ensemble.sdf"), removeHs=False)
            for rank, (row, mol) in enumerate(zip(rows, reader, strict=True), 1):
                source = paths[int(row["source"]) - 1]
                self.assertEqual(digest(out / row["receptor"]), digest(source / "prepared/receptor.cif"))
                record, = load_rows(source, [])
                self.assertEqual(row["pose_sha256"], digest(source / record["pose_file"]))
                self.assertEqual(mol.GetProp("fixed_dock_receptor"), row["receptor"])
                self.assertEqual(mol.GetProp("fixed_dock_rank"), str(rank))
                library = gemmi.cif.read_file(str(source / "prepared/library.cif"))
                original = dict(poses(source, record, library, 3))[int(row["source_model"])]
                np.testing.assert_allclose(mol.GetConformer().GetPositions(),
                                           original.GetConformer().GetPositions(), atol=.000051, rtol=0)
            with self.assertRaisesRegex(ValueError, "distinct"):
                combine([paths[0], paths[0]], root / "duplicate")
            # A single failed receptor preserves the other poses and original source IDs.
            table = paths[0] / "scores.tsv"
            with table.open(newline="") as stream:
                missing, = csv.DictReader(stream, delimiter="\t")
            missing.update(status="no_pose", error="No pose inside box", poses="0", score="", pose_file="")
            with table.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, delimiter="\t", fieldnames=missing)
                writer.writeheader()
                writer.writerow(missing)
            info = combine(paths, root / "partial")
            self.assertEqual(info["missing"], [dict(index=1, source=1, status="no_pose")])
            with (root / "partial/ensemble.tsv").open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), info["poses"])
            self.assertTrue(rows)
            self.assertEqual({r["source"] for r in rows}, {"2"})
            with self.assertRaisesRegex(ValueError, "new output"):
                combine(paths, root / "partial")
            # Prepared files from outside the saved run must never be copied to the output.
            library_path = paths[0] / "prepared/library.cif"
            original = root / "outside.cif"
            library_path.rename(original)
            library_path.symlink_to(original)
            with self.assertRaisesRegex(ValueError, "inside the run directory"):
                combine(paths, root / "invalid")
            library_path.unlink()
            original.rename(library_path)
            with (paths[0] / "prepared/library.cif").open("a") as file:
                file.write("\n# changed\n")
            with self.assertRaisesRegex(ValueError, "same prepared"):
                combine(paths, root / "mismatch")
            self.assertFalse((root / "mismatch").exists())
            with self.assertRaisesRegex(ValueError, "new output"):
                combine(paths, out)
