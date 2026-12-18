"""Small structure, topology, and output-contract tests for the optional CLI."""

from io import StringIO
from contextlib import redirect_stderr
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gemmi
import numpy as np
from openmm import app

import prepare
import relax
from structure import InputError, read_selection, write_cif


def _atom(serial, name, res, chain, seq, xyz, element, group="ATOM"):
    x, y, z = xyz
    return (f"{group:<6}{serial:5d} {name:>4s} {res:>3s} {chain}{seq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{10:6.2f}          {element:>2s}\n")


def _pdb(path, *, chain="A", gap=False, metal=False, ligand=False, metal_xyz=(0, 4, 0)):
    positions = [(i + 1, 3.8 * i) for i in range(8)]
    if gap:
        positions += [(15, 45), (16, 48.8)]
    lines = []
    for seq, base in positions:
        for name, coords, element in (("N", (base, 0, 0), "N"), ("CA", (base + 1.45, 0, 0), "C"),
                                      ("C", (base + 2.47, 0, 0), "C"), ("O", (base + 2.47, 1.23, 0), "O")):
            lines.append(_atom(len(lines) + 1, name, "GLY", chain, seq, coords, element))
    lines.append("TER\n")
    if metal:
        lines.append(_atom(len(lines) + 1, "ZN", "ZN", chain, 500, metal_xyz, "ZN", "HETATM"))
    if ligand:
        lines.append(_atom(len(lines) + 1, "C1", "LIG", chain, 501, (0, 5, 0), "C", "HETATM"))
    path.write_text("".join(lines) + "END\n")


class SelectionTest(unittest.TestCase):
    def test_gap_far_from_pocket_is_not_joined(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "gap.pdb"
            _pdb(path, gap=True)
            selection = read_selection(path, ["A"], np.zeros(3))
            self.assertEqual([len(f) for f in selection.fragments], [8, 2])
            self.assertEqual(selection.audit["gaps"][0]["absent_author_numbers"], 6)
            stream = StringIO()
            write_cif(stream, selection, selection.heavy_atoms, for_openmm=True)
            stream.seek(0)
            topology = app.PDBxFile(stream).topology
            self.assertEqual(topology.getNumChains(), 2)
            relax._check_topology(topology, selection, [])
            a, b = (next(atom for atom in topology.atoms() if int(atom.residue.id) == seq and atom.name == name)
                    for seq, name in ((8, "C"), (9, "N")))
            topology.addBond(a, b)
            with self.assertRaisesRegex(relax.PreparationError, "Unregistered peptide"):
                relax._check_topology(topology, selection, [])
            with self.assertRaisesRegex(InputError, "pocket-proximal peptide break"):
                read_selection(path, ["A"], np.array([25, 0, 0]))

    def test_input_frame_and_native_author_mapping(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdb"
            _pdb(path, chain="B")
            selection = read_selection(path, ["B"], np.zeros(3))
            result = StringIO()
            write_cif(result, selection, selection.all_atoms)
            table = gemmi.cif.read_string(result.getvalue()).sole_block().get_mmcif_category("_atom_site.")
            self.assertTrue(all(c == "P1" for c in table["label_asym_id"]))
            self.assertTrue(all(c == "B" for c in table["auth_asym_id"]))
            self.assertEqual(float(table["Cartn_x"][1]), 1.45)
            exported = Path(temp) / "fixture.cif"
            exported.write_text(result.getvalue())
            rerender = read_selection(exported, ["B"], np.zeros(3))
            np.testing.assert_array_equal(rerender.heavy_atoms[(1, "CA")].xyz, [1.45, 0, 0])
            minimal = gemmi.cif.read_file(str(exported))
            block = minimal.sole_block()
            columns = block.get_mmcif_category("_atom_site.", raw=True)
            del columns["id"]
            block.set_mmcif_category("_atom_site.", columns, raw=True)
            minimal.write_file(str(exported))
            no_row_ids = read_selection(exported, ["B"], np.zeros(3))
            self.assertTrue(no_row_ids.audit["assigned_missing_mmcif_atom_row_ids"])
            np.testing.assert_array_equal(no_row_ids.heavy_atoms[(1, "CA")].xyz, [1.45, 0, 0])
            with self.assertRaisesRegex(InputError, "requested author chain has no protein"):
                read_selection(path, ["A"], np.zeros(3))

    def test_metal_rejected_and_nonpolymer_explicit_omission(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdb"
            _pdb(path, metal=True)
            with self.assertRaises(InputError) as caught:
                read_selection(path, ["A"], np.zeros(3), ["A:500:ZN"])
            self.assertIn("metal", caught.exception.details["unsupported"][0]["reason"])
            _pdb(path, ligand=True)
            with self.assertRaises(InputError):
                read_selection(path, ["A"], np.zeros(3))
            selected = read_selection(path, ["A"], np.zeros(3), ["A:501:LIG"])
            self.assertIn("explicitly excluded", selected.audit["nonprotein_dispositions"][0]["action"])

    def test_distant_spectator_ion_stays_at_observed_position_in_docking_cif(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdb"
            _pdb(path, metal=True, metal_xyz=(63, 0, 0))
            selection = read_selection(path, ["A"], np.zeros(3))
            self.assertEqual(len(selection.spectators), 1)
            for for_openmm in (False, True):
                stream = StringIO()
                write_cif(stream, selection, selection.all_atoms, for_openmm=for_openmm)
                table = gemmi.cif.read_string(stream.getvalue()).sole_block().get_mmcif_category("_atom_site.")
                self.assertEqual("ZN" in table["type_symbol"], not for_openmm)
                if not for_openmm:
                    self.assertEqual(float(table["Cartn_x"][-1]), 63)


class HydrogenAndCliTest(unittest.TestCase):
    def test_frame_options_before_output_creation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdb"
            _pdb(path)
            out = Path(temp) / "out"
            base = ["--receptor", str(path), "--chain", "A", "--center", "0", "0", "0", "--out-dir", str(out)]
            for extra in (["--frames-ps", "0", "0"], ["--frames-ps", "-4"], ["--frames-ps", "2", "1"],
                          ["--frames-ps", "1", "1"], ["--frames-ps", "1", "--no-minimization"],
                          ["--md-platform", "CPU"], ["--frames-ps", "1", "--md-platform", "unknown"]):
                with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    prepare.main([*base, *extra])
                self.assertFalse(out.exists())

    def test_frame_request_and_failure_preserve_accepted_minimum(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "fixture.pdb"
            _pdb(path)
            seen = []

            def accepted(selection, output, report, repair_only):
                self.assertFalse(repair_only)
                (output / "minimized.cif").write_text("minimum")
                report["outputs"]["minimized"] = "minimized.cif"
                report["minimization_status"] = "accepted"
                return "topology", "minimum", "environment", "histidines"

            def sample(selection, topology, minimum, environment, histidines, output, report, times, platform):
                self.assertEqual((topology, minimum, environment, histidines),
                                 ("topology", "minimum", "environment", "histidines"))
                seen.append((times, platform))
                report["sampling"] = {"status": "running"}
                if platform == "OpenCL":
                    raise relax.PreparationError("test rejected snapshot")
                report["sampling"]["status"] = "accepted"

            with patch.dict(sys.modules, {"snapshots": SimpleNamespace(sample_frames=sample)}), patch.object(
                relax, "prepare", accepted
            ):
                for name, extra, code in (("default", [], 0), ("cpu", ["--frames-ps", "0", "2", "6"], 0),
                                          ("gpu", ["--frames-ps", "5", "--md-platform", "OpenCL"], 1)):
                    out = root / name
                    args = ["--receptor", str(path), "--chain", "A", "--center", "0", "0", "0",
                            "--out-dir", str(out), *extra]
                    with redirect_stderr(StringIO()):
                        self.assertEqual(prepare.main(args), code)
                    report = json.loads((out / "quality.json").read_text())
                    self.assertEqual(report["output_sha256"]["minimized"], prepare._digest(out / "minimized.cif"))
                    self.assertEqual(report["minimization_status"], "accepted")
                    if extra:
                        self.assertEqual(report["sampling"]["status"], "failed" if code else "accepted")
                    else:
                        self.assertNotIn("sampling", report)
            self.assertEqual(seen, [([0, 2, 6], "CPU"), ([5], "OpenCL")])

    def test_reseed_preserves_heavy_atoms(self):
        original = np.array([[0., 0., 0.], [.96, 0., 0.], [1.0, 0., 0.]])
        environment = {1: (0, "O", np.array([2]))}
        broken, _ = relax._hydrogen_issues(original, environment)
        self.assertEqual(broken, {1})
        updated, reseeded = relax._reseed(original, environment)
        self.assertEqual(reseeded, {1})
        np.testing.assert_array_equal(updated[[0, 2]], original[[0, 2]])
        self.assertAlmostEqual(np.linalg.norm(updated[1] - updated[0]), .96)
        self.assertFalse(relax._hydrogen_issues(updated, environment)[0])

    def test_failed_input_writes_quality_without_prepared_files(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "fixture.pdb"
            _pdb(path, metal=True)
            output = Path(temp) / "out"
            status = prepare.main(["--receptor", str(path), "--chain", "A", "--center", "0", "0", "0",
                                   "--out-dir", str(output)])
            self.assertEqual(status, 1)
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["quality.json"])
            self.assertEqual(json.loads((output / "quality.json").read_text())["status"], "failed")

    def test_no_minimization_and_failed_minimization_leave_distinct_outputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "fixture.pdb"
            _pdb(path)
            selection = read_selection(path, ["A"], np.zeros(3))
            stream = StringIO()
            write_cif(stream, selection, selection.heavy_atoms, for_openmm=True)
            stream.seek(0)
            model = app.PDBxFile(stream)
            xyz = relax.coordinates(model.positions)

            def mocked_repair(selected, platform, report):
                report["repaired_quality"] = {"severe_heavy_overlap_count": 0}
                return model.topology, xyz, {}, {}

            with patch.object(relax, "_repair", mocked_repair), patch.object(
                relax, "_minimize", side_effect=relax.PreparationError("test rejected minimum"),
            ) as minimized:
                for name, no_minimization, expected in (("repair", True, 0), ("reject", False, 1)):
                    output = root / name
                    args = ["--receptor", str(path), "--chain", "A", "--center", "0", "0", "0",
                            "--out-dir", str(output)]
                    if no_minimization:
                        args.append("--no-minimization")
                    self.assertEqual(prepare.main(args), expected)
                    self.assertEqual(sorted(p.name for p in output.iterdir()), ["original.cif", "quality.json", "repaired.cif"])
                    quality = json.loads((output / "quality.json").read_text())
                    self.assertEqual(quality["minimization_status"], "not_requested" if no_minimization else "failed")
            self.assertEqual(minimized.call_count, 1)


if __name__ == "__main__":
    unittest.main()
