"""Exercise the public mixed-format docking command with the native engine."""

import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
BEN = ROOT / "benchmarks/components/BEN.cif"
TRYPSIN = ROOT / "benchmarks/structures/3PTB.cif"
POSE_RANKER = ROOT / "benchmarks/weights/pose-pool.fdpose"
NATIVE = Path(os.environ.get("FIXED_DOCK_TEST_BINARY", ROOT / "build/fixed-dock"))
BOND_TABLE = """@<TRIPOS>MOLECULE
ethyne
4 3 0 0 0
SMALL
NO_CHARGES
@<TRIPOS>ATOM
1 C1 0.000 0.000 0.000 C.1 1 LIG 0.000
2 C2 1.200 0.000 0.000 C.1 1 LIG 0.000
3 H1 -1.060 0.000 0.000 H 1 LIG 0.000
4 H2 2.260 0.000 0.000 H 1 LIG 0.000
@<TRIPOS>BOND
1 1 2 3
2 1 3 1
3 2 4 1
"""


class IsotopeInputTests(unittest.TestCase):
    def test_unsupported_labels_are_not_silently_erased(self):
        from fixed_dock.inputs import Record, prepare_record

        with TemporaryDirectory() as tmp:
            for text in ("[13CH3]CO", "[3H]CC"):
                for payload in (text, Chem.MolFromSmiles(text)):
                    with self.subTest(text=text, kind=type(payload).__name__):
                        with self.assertRaisesRegex(ValueError, "isotope"):
                            prepare_record(Record("isotope", payload), Path(tmp), 1, False, "supplied")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_deuterium_round_trip_in_prepared_input(self):
        from fixed_dock.inputs import Record, prepare_record
        from benchmarks.run import read_ccd

        with TemporaryDirectory() as tmp:
            path, _ = prepare_record(Record("deuterated", "[2H]CC"), Path(tmp), 1, False, "supplied")
            prepared, _ = read_ccd(path)
            labels = [(a.GetAtomicNum(), a.GetIsotope()) for a in prepared.GetAtoms() if a.GetIsotope()]
            self.assertEqual(labels, [(1, 2)])


@unittest.skipUnless(NATIVE.is_file(), "Build fixed-dock or set FIXED_DOCK_TEST_BINARY.")
class MixedInputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def invoke(self, receptor, *args, code=0, site=("--center", "-1.7591", "14.4610", "16.9158")):
        destination = self.directory / "out"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "fixed_dock", "--native", str(NATIVE.resolve()),
             "--receptor", str(receptor), "--chain", "A", *site, "--out-dir", str(destination),
             "--threads", "1", *map(str, args)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )
        self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
        return destination

    def test_pdb_and_mixed_ligand_library(self):
        receptor = self.directory / "protein.pdb"
        structure = gemmi.read_structure(str(TRYPSIN))
        structure.write_pdb(str(receptor))
        smi = self.directory / "ligands.smi.gz"
        with gzip.open(smi, "wt") as stream:
            stream.write("SMILES ID\nNC(=N)c1ccccc1 first ligand\ninvalid!! malformed\n")
        sdf = self.directory / "molecules.sdf"
        mol = Chem.AddHs(Chem.MolFromSmiles("NC(=N)c1ccccc1"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=14), 0)
        mol.SetProp("_Name", "SDF 3D")
        two_d = Chem.MolFromSmiles("CCO")
        AllChem.Compute2DCoords(two_d)
        two_d.SetProp("_Name", "SDF 2D")
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)
            writer.write(two_d)
        mold = self.directory / "single.mol"
        Chem.MolToMolFile(mol, str(mold))
        mol2 = self.directory / "single.mol2"
        mol2.write_text(BOND_TABLE)
        out = self.invoke(receptor, "--ligand", smi, "--ligand", sdf, "--ligand", mold,
                          "--ligand", mol2, "--ligand", BEN, "--keep-prepared", code=1)
        with (out / "scores.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([r["status"] for r in rows], ["docked", "preparation_failed"] + ["docked"] * 5)
        self.assertEqual([r["preparation"] for r in rows[:5]],
                         ["embedded", "", "supplied-3d", "embedded", "supplied-3d"])
        self.assertEqual(rows[0]["id"], "first ligand")
        self.assertEqual(rows[2]["pose_file"], "poses/ligand-2-poses.cif")
        self.assertTrue((out / rows[2]["pose_file"]).is_file())
        self.assertEqual(len(gemmi.cif.read_file(str(out / "prepared/library.cif"))), 6)
        self.assertEqual(json.loads((out / "run.json").read_text())["docked"], 6)

    def test_unsupported_element_does_not_abort_batch(self):
        out = self.invoke(ROOT / "benchmarks/structures/3HS4.cif",
                          "--smiles", "CCO", "--smiles", "C[Te]C", "--smiles", "CCN",
                          "--scores-only", "--starts", 6, "--keep-prepared",
                          site=("--cocrystal-instance", "D"), code=1)
        with (out / "scores.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([r["status"] for r in rows], ["docked", "preparation_failed", "docked"])
        self.assertIn("element Te", rows[1]["error"])
        self.assertEqual([b.name for b in gemmi.cif.read_file(str(out / "prepared/library.cif"))],
                         ["candidate_1", "candidate_3"])

    def test_mmcif_cocrystal_center_and_scores_only(self):
        out = self.invoke(TRYPSIN, "--smiles", "NC(=N)c1ccccc1", "--scores-only",
                          site=("--cocrystal-instance", "C"))
        report = json.loads((out / "run.json").read_text())
        self.assertAlmostEqual(report["center"][0], -1.7591, places=3)
        self.assertEqual(report["docked"], 1)
        self.assertFalse((out / "poses").exists())

    def test_search_controls_match_native(self):
        weights = ROOT / "benchmarks/weights/casf-two-range.fdweights"
        flags = ["--starts", "72", "--box-restart", "24", "--diverse-conformers",
                 "--relax-box", "--staged", "--score-weights", str(weights)]
        out = self.invoke(TRYPSIN, "--ligand", BEN, "--keep-prepared", *flags)
        report = json.loads((out / "run.json").read_text())
        self.assertEqual((report["starts"], report["box_restart"]), (72, 24))
        self.assertTrue(report["relax_box"] and report["diverse_conformers"] and report["staged"])
        self.assertEqual(report["score_weights"], str(weights))
        direct = self.directory / "direct.cif"
        subprocess.run([str(NATIVE.resolve()), "--receptor", str(TRYPSIN), "--chain", "A",
                        "--ligand", str(out / "prepared/library.cif"), "--center", "-1.7591", "14.4610", "16.9158",
                        "--size", "20", "20", "20", "--threads", "1", "--seed", "1",
                        "--modes", "9", "--out", str(direct), *flags], check=True, capture_output=True)
        self.assertEqual(direct.read_bytes(), (out / "poses/ligand-1-poses.cif").read_bytes())

    def test_search_presets_and_thread_replay(self):
        weights = ROOT / "benchmarks/weights/casf-two-range.fdweights"
        for preset, restarts in (("thorough", 128), ("iterative", 1536)):
            with self.subTest(preset=preset), TemporaryDirectory() as temp:
                self.directory = Path(temp)
                out = self.invoke(TRYPSIN, "--ligand", BEN, "--keep-prepared", "--" + preset,
                                  "--score-weights", weights)
                report = json.loads((out / "run.json").read_text())
                self.assertEqual(report["search_preset"], preset)
                self.assertEqual(report["basin_restart"], restarts)
                self.assertEqual((report["starts"], report["box_restart"]), (768, 256))
                direct = self.directory / "replay.cif"
                flags = ["--iterative"] if preset == "iterative" else [
                    "--starts", "768", "--conformers", "120", "--orientations", "128",
                    "--steps", "64", "--box-restart", "256", "--basin-restart", "128",
                    "--diverse-conformers", "--relax-box"]
                subprocess.run([str(NATIVE.resolve()), "--receptor", str(TRYPSIN), "--chain", "A",
                                "--ligand", str(out / "prepared/library.cif"), "--center",
                                "-1.7591", "14.4610", "16.9158", "--size", "20", "20", "20",
                                "--threads", "4", "--seed", "1", "--score-weights", str(weights),
                                "--out", str(direct), *flags], check=True, capture_output=True)
                self.assertEqual(direct.read_bytes(), (out / "poses/ligand-1-poses.cif").read_bytes())

    def test_pose_ranker_replay_and_first_pose_energy(self):
        out = self.invoke(TRYPSIN, "--ligand", BEN, "--keep-prepared", "--pose-ranker", POSE_RANKER)
        report = json.loads((out / "run.json").read_text())
        self.assertEqual(report["pose_ranker"], str(POSE_RANKER))
        self.assertEqual(report["search_preset"], "thorough")
        self.assertEqual((report["starts"], report["box_restart"], report["basin_restart"]), (768, 256, 128))
        pose_file = out / "poses/ligand-1-poses.cif"
        poses = gemmi.cif.read_file(str(pose_file)).sole_block()
        energies = [float(x) for x in poses.find_values("_fixed_dock_pose.score")]
        self.assertEqual(len(energies), 9)
        with (out / "scores.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]["score"]), energies[0])

        direct = self.directory / "replay.cif"
        command = [str(NATIVE.resolve()), "--receptor", str(TRYPSIN), "--chain", "A",
                   "--ligand", str(out / "prepared/library.cif"), "--center", "-1.7591", "14.4610",
                   "16.9158", "--size", "20", "20", "20", "--threads", "3", "--seed", "1",
                   "--pose-ranker", str(POSE_RANKER), "--thorough"]
        subprocess.run([*command, "--modes", "9", "--out", str(direct)], check=True, capture_output=True)
        self.assertEqual(direct.read_bytes(), pose_file.read_bytes())
        scores = subprocess.run([*command, "--modes", "1", "--scores-out", "-"],
                                capture_output=True, text=True, check=True)
        row = next(csv.DictReader(scores.stdout.splitlines(), delimiter="\t"))
        self.assertEqual(float(row["score"]), energies[0])

    def test_reject_invalid_pose_ranker_before_writing(self):
        model = self.directory / "invalid.fdpose"
        output = self.directory / "unused.cif"
        valid = "FDPOSE1 binary 1 L 0 rank 1 L 0 density 1 L 0"
        for text in ("", "FDWEIGHTS1", "FDPOSE1 rank 1 L 0", "FDPOSE1 binary 513",
                     "FDPOSE1 binary 1 L nan", "FDPOSE1 binary 1 S 195 0 L 1 L 2",
                     "FDPOSE1 binary 1 " + "S 0 0 " * 13 + "L 1 " * 14,
                     valid[:-1], valid + " extra"):
            with self.subTest(data=text[:40]):
                model.write_text(text)
                result = subprocess.run([str(NATIVE.resolve()), "--receptor", str(TRYPSIN),
                                         "--ligand", str(BEN), "--center", "0", "0", "0",
                                         "--size", "20", "20", "20", "--out", str(output),
                                         "--pose-ranker", str(model)], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("pose", result.stderr)
                self.assertFalse(output.exists())

    def test_conflicting_search_budgets(self):
        for flags in (("--thorough", "--iterative"), ("--iterative", "--starts", "96"),
                      ("--thorough", "--box-restart", "0"), ("--staged", "--thorough"),
                      ("--pose-ranker", str(POSE_RANKER), "--starts", "128")):
            with self.subTest(flags=flags):
                self.assertFalse(self.invoke(TRYPSIN, "--ligand", BEN, *flags, code=2).exists())
                result = subprocess.run([str(NATIVE.resolve()), "--receptor", str(TRYPSIN),
                                         "--ligand", str(BEN), "--center", "0", "0", "0",
                                         "--size", "20", "20", "20", "--out", str(self.directory / "bad.cif"),
                                         *flags], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("preset", result.stderr)

    def test_invalid_restart_budget_leaves_no_output(self):
        self.assertFalse(self.invoke(TRYPSIN, "--ligand", BEN, "--relax-box", code=2).exists())
        for count in (-1, 99905):
            output = self.invoke(TRYPSIN, "--ligand", BEN, "--box-restart", count, code=2)
            self.assertFalse(output.exists())

    def test_missing_chain_is_rejected_before_writing(self):
        output = self.invoke(TRYPSIN, "--chain", "nonexistent", "--ligand", BEN, code=2)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
