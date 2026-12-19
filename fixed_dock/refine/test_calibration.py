"""Exercise prepared-pocket calibration and query policy through the public CLI."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from benchmarks.pose_ranking.history import plan_history
from benchmarks.run import place
from fixed_dock import history
from fixed_dock.templates import deposited_ligand, digest

from . import __main__ as cli, _anchors, calibration, precision
from .physics import basis
from .prediction import Refined

ROOT = Path(__file__).resolve().parents[2]
RECEPTOR = ROOT / "benchmarks/structures/3HS4.cif"
CCD = ROOT / "benchmarks/components/AZM.cif"
SOURCE = ROOT / "benchmarks/astex/structures/1OQ5.cif"
SOURCE_CCD = ROOT / "benchmarks/astex/components/CEL.cif"


class PocketCalibrationTests(TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.pocket = self.work / "pocket"
        self.archive = self.work / "archive"
        self.archive.write_bytes(b"archive fixture")
        _, observed, _ = deposited_ligand(RECEPTOR, "D", CCD)
        self.center = observed.mean(axis=0)

    def run_cli(self, module, *args, status=0):
        stderr = io.StringIO()
        with patch.object(sys, "argv", [module.__name__, *map(str, args)]), redirect_stdout(io.StringIO()):
            with redirect_stderr(stderr):
                if status == 2:
                    with self.assertRaises(SystemExit) as exit_info:
                        module.main()
                    self.assertEqual(exit_info.exception.code, 2)
                else:
                    actual = module.main()
                    out = Path(args[args.index("--out-dir") + 1])
                    diagnostics = out / "ranking.jsonl"
                    detail = diagnostics.read_text() if diagnostics.is_file() else ""
                    self.assertEqual(actual, status, stderr.getvalue() + detail)
        return stderr.getvalue()

    def positioned(self, smiles, name):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=441), 0)
        # Deliberately retain a noncanonical heavy-atom order.
        order = list(range(molecule.GetNumAtoms()))
        order[:molecule.GetNumHeavyAtoms()] = reversed(order[:molecule.GetNumHeavyAtoms()])
        molecule = Chem.RenumberAtoms(molecule, order)
        xyz = molecule.GetConformer().GetPositions()
        molecule = place(molecule, xyz - xyz.mean(axis=0) + self.center)
        molecule.SetProp("_Name", name)
        return molecule

    def aligned_inputs(self):
        first = self.positioned("CC(=O)N", "amide")
        second = self.positioned("c1ccncc1", "aromatic")
        third = self.positioned("C[NH2+]CCO", "cation")
        sdf = self.work / "earlier.sdf"
        mol = self.work / "earlier.mol"
        with Chem.SDWriter(str(sdf)) as stream:
            stream.write(first)
            stream.write(second)
        Chem.MolToMolFile(third, str(mol))
        return sdf, mol, [first, second, third]

    def prepare(self, *input_args, calibrate=True, status=0, out=None):
        options = ("--calibrate", "--archive-binary", self.archive, "--threads", 1, "--timeout", 1.) if calibrate else ()
        return self.run_cli(history, "prepare", "--receptor", RECEPTOR, "--chain", "A",
                            "--center", *self.center, "--size", 17., 19., 21., *input_args,
                            *options, "--out-dir", out or self.pocket, status=status)

    @staticmethod
    def synthetic_archive(binary, receptor, ccd, center, size, **options):
        names, molecule = calibration._names(ccd)
        xyz = molecule.GetConformer().GetPositions()
        xyz += np.asarray(center) - xyz.mean(axis=0)
        poses = np.array([xyz + shift for shift in (0., .1, -.2, .3)], dtype=np.float32)
        return dict(ccd_names=names, poses_A=poses, native_energy=np.array([-3., -2., -1., 0.]),
                    evidence=np.array([.3, .5, .1, 0.]), preference=np.array([.2, .9, .1, 0.]),
                    baseline_indices=np.array([0, 1, 2, 3]), ranked_indices=np.array([1, 0, 2, 3]))

    def test_mixed_complex_sdf_and_mol_keep_atom_order_and_failed_redocks(self):
        sdf, mol, specimens = self.aligned_inputs()
        calls = []

        def redock(binary, receptor, ccd, center, size, **options):
            pool = self.synthetic_archive(binary, receptor, ccd, center, size, **options)
            calls.append((Path(receptor).read_bytes(), center, size, options, pool))
            if len(calls) == 2:
                raise subprocess.TimeoutExpired(str(binary), options["timeout"])
            if len(calls) == 3:
                raise RuntimeError("native failed")
            if len(calls) == 4:
                pool["baseline_indices"] = np.array([0])
            if len(calls) == 1:
                pool["baseline_indices"] = np.array([2, 0, 1])
            return pool

        with patch.object(calibration, "predict", side_effect=redock):
            self.prepare("--template", SOURCE, "A", "C", SOURCE_CCD, "--bound", sdf, "--bound", mol)
        receptor, profile, templates, examples = calibration.load(self.pocket)
        report = json.loads((self.pocket / "calibration.json").read_bytes())
        records = report["records"]
        self.assertEqual((profile["redocked"], len(templates), len(examples)), (1, 4, 4))
        self.assertEqual([r["kind"] for r in profile["templates"]], ["complex", "aligned", "aligned", "aligned"])
        self.assertEqual(list(examples), ["1OQ5.cif/A/C/CEL", "earlier.sdf/1/amide",
                                          "earlier.sdf/2/aromatic", "earlier.mol/1/cation"])
        self.assertEqual([r["status"] for r in records], ["ok", "timeout", "search_failed", "insufficient_poses"])
        self.assertTrue(all(r["alternatives"] is None for r in records[1:]))
        self.assertEqual(report["archive_sha256"], digest(self.archive))
        self.assertEqual(calls[0][0], SOURCE.read_bytes())
        self.assertTrue(all(call[0] == receptor.read_bytes() for call in calls[1:]))
        self.assertTrue(all((call[2], call[3]) == ([20.] * 3, dict(chain="A", seed=1, threads=1, timeout=1.))
                            for call in calls))
        source_graph, source_xyz, _ = deposited_ligand(SOURCE, "C", SOURCE_CCD)
        note = profile["templates"][0]
        rotation, shift = np.asarray(note["rotation"]), np.asarray(note["shift"])
        self.assertEqual(tuple(records[0]["atom_names"]), tuple(a.GetProp("ccd_name") for a in source_graph.GetAtoms()))
        np.testing.assert_allclose(templates[0].coordinates, source_xyz @ rotation + shift, rtol=0., atol=1e-8)
        np.testing.assert_allclose(calls[0][1], source_xyz.mean(axis=0), rtol=0., atol=5e-7)
        pool = calls[0][4]
        expected = pool["poses_A"][pool["baseline_indices"]].astype(float) @ rotation + shift
        np.testing.assert_array_equal(examples[templates[0].source_id]["alternatives"], expected)
        plan = plan_history(Chem.MolFromSmiles("CCOC"), templates, query_source_id="new", pocket_center=self.center)
        anchors, donors = precision._references(plan, examples)
        self.assertEqual((len(anchors), len(donors)), (4, 1))
        self.assertEqual(donors[0]["ccd"].name, "reference-1.cif")
        for index, (specimen, template, record) in enumerate(zip(specimens, templates[1:], records[1:], strict=True), 1):
            with self.subTest(source=template.source_id):
                heavy = Chem.RemoveHs(specimen)
                names, graph = calibration._names(examples[template.source_id]["ccd"])
                self.assertEqual(names, tuple(record["atom_names"]))
                self.assertEqual(names, tuple(f"{a.GetSymbol().upper()}{i}" for i, a in enumerate(heavy.GetAtoms(), 1)))
                self.assertTrue(calibration._same_order(heavy, graph))
                self.assertTrue(calibration._same_order(graph, template.molecule))
                np.testing.assert_allclose(heavy.GetConformer().GetPositions(), template.coordinates, rtol=0., atol=5.1e-5)
                np.testing.assert_allclose(graph.GetConformer().GetPositions(), template.coordinates, rtol=0., atol=1e-7)
                np.testing.assert_allclose(calls[index][1], template.coordinates.mean(axis=0), rtol=0., atol=5.1e-7)
        for template in templates:
            with self.subTest(typed=template.source_id):
                reference = examples[template.source_id]
                typed = _anchors._read_ccd(reference["ccd"], reference["names"])
                atoms = list(template.molecule.GetAtoms())
                np.testing.assert_array_equal(typed.elements, [atom.GetAtomicNum() for atom in atoms])
                np.testing.assert_array_equal(typed.charge, [atom.GetFormalCharge() for atom in atoms])
                np.testing.assert_array_equal(typed.aromatic, [atom.GetIsAromatic() for atom in atoms])

    def test_native_order_disagreement_prevents_publishing_pocket(self):
        sdf, _, _ = self.aligned_inputs()

        def wrong_order(*args, **kwargs):
            pool = self.synthetic_archive(*args, **kwargs)
            pool["ccd_names"] = pool["ccd_names"][::-1]
            return pool

        with patch.object(calibration, "predict", side_effect=wrong_order):
            error = self.prepare("--bound", sdf, status=2)
        self.assertIn("changed the order of the atoms", error)
        self.assertFalse(self.pocket.exists())

    def test_bad_second_bound_record_prevents_calibration(self):
        sdf = self.work / "broken.sdf"
        first = self.positioned("CC(=O)N", "first")
        with Chem.SDWriter(str(sdf)) as stream:
            stream.write(first)
        with sdf.open("a", encoding="utf-8") as stream:
            stream.write("broken\n\n\ninvalid counts\n$$$$\n")
        with rdBase.BlockLogs(), patch.object(calibration, "predict") as redock:
            message = self.prepare("--bound", sdf, status=2)
        self.assertIn("broken.sdf record 2 failed", message)
        redock.assert_not_called()
        self.assertFalse(self.pocket.exists())

    def test_tampered_receptor_and_calibration_files_are_rejected(self):
        sdf, _, _ = self.aligned_inputs()
        with patch.object(calibration, "predict", side_effect=self.synthetic_archive):
            self.prepare("--bound", sdf)
        for name, message in (("receptor.cif", "modified receptor"), ("template-1.mol", "Modified template 1"),
                              ("calibration.json", "Modified pocket calibration"),
                              ("reference-1.cif", "Modified calibration reference 1")):
            with self.subTest(file=name):
                path = self.pocket / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, message):
                    calibration.load(self.pocket)
                path.write_bytes(original)
        # Even if the checksum is updated, inconsistent declared atom order is rejected.
        manifest, receipt = (self.pocket / name for name in ("calibration.json", "pocket.json"))
        data = json.loads(manifest.read_bytes())
        data["records"][0]["atom_names"].reverse()
        manifest.write_text(json.dumps(data))
        info = json.loads(receipt.read_bytes())
        info["calibration_sha256"] = digest(manifest)
        receipt.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "Calibration atom order changed"):
            calibration.load(self.pocket)
        out = self.work / "bad-refine"
        with (patch.object(cli, "library"), patch.object(basis, "_configure"),
              patch.object(cli, "check_models", return_value={}), patch.object(cli, "predict") as search):
            message = self.run_cli(cli, "--pocket", self.pocket, "--smiles", "CCO", "--archive-binary", self.archive,
                                   "--refinement-library", self.archive, "--out-dir", out, status=2)
        self.assertIn("Calibration atom order changed", message)
        search.assert_not_called()
        self.assertFalse(out.exists())

    def test_refine_pocket_filters_source_and_connectivity_and_accepts_legacy(self):
        sdf, mol, _ = self.aligned_inputs()
        query = self.work / "query.mol"
        # A charged tautomer of acetamide has the same heavy connectivity as the
        # first SDF donor. The arbitrary title matches the distinct aromatic donor.
        molecule = self.positioned("CC(O)=[NH2+]", "earlier.sdf/2/aromatic")
        Chem.MolToMolFile(molecule, str(query))
        legacy = self.work / "legacy"
        with patch.object(calibration, "predict", side_effect=self.synthetic_archive):
            self.prepare("--bound", sdf, "--bound", mol)
            self.prepare("--bound", sdf, "--bound", mol, calibrate=False, out=legacy)
        self.assertEqual(calibration.load(legacy)[3], {})
        self.assertFalse((legacy / "calibration.json").exists())
        expected_exclusions = {
            "earlier.sdf/1/amide": "identical_query_graph", "earlier.sdf/2/aromatic": "query_source",
        }

        def inspect_plan(receptor, path, pool, model_dir, native, *, plan, examples, **options):
            self.assertEqual({r.source_id: r.status for r in plan.rejected}, expected_exclusions)
            self.assertEqual([r.source_id for r in plan.templates], ["earlier.mol/1/cation"])
            anchors, donors = precision._references(plan, examples)
            typed = receptor.parent == self.pocket
            self.assertEqual((len(anchors), len(donors)), (int(typed), int(typed)))
            if typed:
                np.testing.assert_array_equal(anchors[0]["xyz"], plan.coordinates[0])
                np.testing.assert_array_equal(donors[0]["poses"][0], plan.coordinates[0])
                self.assertEqual(anchors[0]["names"], calibration._names(anchors[0]["ccd"])[0])
            self.assertEqual(options, dict(chain="A", modes=2, threads=1))
            order = pool["ranked_indices"][:2]
            poses = pool["poses_A"][order].astype(float)
            return Refined(order, poses, poses, pool["native_energy"][order],
                           dict(fallback=None, displacement_A=[0., 0.], typed_ligands=len(anchors),
                                calibrated_ligands=len(donors)))

        history_orders = []
        for pocket in (self.pocket, legacy):
            with self.subTest(pocket=pocket.name):
                history_out = self.work / (pocket.name + "-history")
                with patch.object(history, "predict", side_effect=self.synthetic_archive):
                    self.run_cli(history, "dock", "--pocket", pocket, "--ligand", query, "--modes", 2,
                                 "--archive-binary", self.archive, "--out-dir", history_out)
                ranking = json.loads((history_out / "ranking.jsonl").read_bytes())
                self.assertEqual({r["source_id"]: r["status"] for r in ranking["rejected"]}, expected_exclusions)
                history_orders.append(ranking["final_order"])
                out = self.work / (pocket.name + "-output")
                with (patch.object(cli, "library"), patch.object(basis, "_configure"),
                      patch.object(cli, "check_models", return_value={}),
                      patch.object(cli, "predict", side_effect=self.synthetic_archive) as search,
                      patch.object(precision, "predict", side_effect=inspect_plan) as rank):
                    self.run_cli(cli, "--pocket", pocket, "--ligand", query, "--modes", 2,
                                 "--archive-binary", self.archive, "--refinement-library", self.archive,
                                 "--out-dir", out)
                self.assertEqual(rank.call_count, 1)
                np.testing.assert_array_equal(search.call_args.args[3], self.center)
                self.assertEqual(search.call_args.args[4], [17., 19., 21.])
                report = json.loads((out / "run.json").read_bytes())
                self.assertEqual(report["pocket_sha256"], digest(pocket / "pocket.json"))
                self.assertEqual((report["docked"], report["requested"]), (1, 1))
                self.assertEqual((out / "prepared/receptor.cif").read_bytes(), (pocket / "receptor.cif").read_bytes())
        self.assertEqual(history_orders[0], history_orders[1])

    def test_pocket_rejects_conflicting_site_arguments_before_output(self):
        out = self.work / "out"
        for extra in (("--receptor", RECEPTOR), ("--chain", "A"), ("--size", 20, 20, 20), ("--method", "both")):
            with self.subTest(extra=extra):
                message = self.run_cli(cli, "--pocket", self.pocket, "--smiles", "CCO", "--out-dir", out,
                                       *extra, status=2)
                self.assertIn("--pocket requires precision", message)
                self.assertFalse(out.exists())
