"""Exercise the public command and independent-site Precision box."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rdkit import Chem

from docking.cli import main
from docking.site import site_box, site_coordinates


ROOT = Path(__file__).resolve().parents[1]


class DockingCommandTests(unittest.TestCase):
    def test_help_without_chemistry_dependencies(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "bin" / "docking"), "--help"],
                                cwd=ROOT.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("docking jade --help", result.stdout)
        self.assertIn("docking plumbline --help", result.stdout)
        self.assertIn("docking cpu --help", result.stdout)
        self.assertIn("docking gpu --help", result.stdout)

    def test_version_and_profiles_without_chemistry_dependencies(self):
        from docking import __version__
        self.assertIn(f"project(docking VERSION {__version__} ", (ROOT / "CMakeLists.txt").read_text())
        cli = [sys.executable, "-S", str(ROOT / "bin/docking")]
        for args, want in [(["--version"], "docking " + __version__),
                           (["profiles", "--help"], "--max-mean")]:
            p = subprocess.run([*cli, *args], cwd=ROOT.parent, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn(want, p.stdout)

    def test_cpu_help(self):
        with redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as context:
            main(["cpu", "--help"])
        self.assertEqual(context.exception.code, 0)
        self.assertIn("usage: docking cpu", output.getvalue())
        self.assertIn("--site", output.getvalue())

    def test_plumbline_help_and_profile(self):
        with redirect_stdout(StringIO()) as text, self.assertRaises(SystemExit) as error:
            main(["plumbline", "--help"])
        self.assertEqual(error.exception.code, 0)
        self.assertIn("usage: docking plumbline", text.getvalue())
        self.assertIn("lugwall", text.getvalue())
        self.assertNotIn("--site", text.getvalue())
        with patch("benchmarks.plumbline.__main__.run") as run:
            main(["plumbline", "lanyard", "--receptor", "r.pdb", "--ligand", "q.sdf",
                  "--center", "0", "1", "-2", "--size", "20", "21", "22",
                  "--modes", "1", "--out", "poses.sdf", "--explain"])
        args = run.call_args.args[0]
        self.assertEqual(args.modes, 1)
        self.assertEqual(args.center, [0, 1, -2])
        self.assertEqual(args.weights.name, "lanyard.json")
        self.assertTrue(args.explain and args.cofactors and args.strain_guard)

    def test_cpu_forwards_precision_options(self):
        with patch("docking.refine.__main__.run", return_value=1) as run:
            status = main(["cpu", "--receptor", "protein.cif", "--smiles", "CCO", "--center", "1", "2", "3",
                           "--out-dir", "result", "--threads", "2"])
        self.assertEqual(status, 1)
        args = run.call_args.args[0]
        self.assertEqual(args.method, "precision")
        self.assertEqual(args.center, [1, 2, 3])
        self.assertEqual(args.threads, 2)

    def test_gpu_forwards_options_and_exit_status(self):
        run = Mock(return_value=1)
        with patch.dict(sys.modules, {"docking.gpu.mooring_cli": SimpleNamespace(main=run)}):
            self.assertEqual(main(["gpu", "--site", "site.sdf", "--out-dir", "result"]), 1)
        run.assert_called_once_with(["--site", "site.sdf", "--out-dir", "result"], prog="docking gpu")

    def test_invalid_engine(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as context:
            main(["unknown"])
        self.assertEqual(context.exception.code, 2)


class SiteTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "site.sdf"
        mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetAtomPosition(0, (-2., 3., 5.))
        conf.SetAtomPosition(1, (22., 7., 9.))
        # Explicit hydrogens must have no effect on the heavy-atom box.
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 1:
                conf.SetAtomPosition(atom.GetIdx(), (200., 200., 200.))
        mol.AddConformer(conf)
        with Chem.SDWriter(str(self.path)) as writer:
            writer.write(mol)

    def test_site_box(self):
        self.assertEqual(site_coordinates(self.path).tolist(), [[-2., 3., 5.], [22., 7., 9.]])
        self.assertEqual(len(site_coordinates(self.path, heavy_only=False)), 8)
        self.assertEqual(site_box(self.path), ([10., 5., 7.], [32., 20., 20.]))
        with patch("docking.refine.__main__.run", return_value=0) as run:
            self.assertEqual(main(["cpu", "--receptor", "protein.cif", "--smiles", "CCO",
                                   "--site", str(self.path), "--out-dir", "result"]), 0)
        self.assertEqual(run.call_args.args[0].center, [10., 5., 7.])
        self.assertEqual(run.call_args.args[0].size, [32., 20., 20.])

    def test_site_excludes_other_box_inputs(self):
        args = ["cpu", "--receptor", "protein.cif", "--smiles", "CCO",
                "--site", str(self.path), "--out-dir", "result"]
        for option in ("--center", "--size"):
            with self.subTest(option=option), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as context:
                main([*args, option, "1", "2", "3"])
            self.assertEqual(context.exception.code, 2)

    def test_reject_multiple_site_molecules(self):
        self.path.write_bytes(self.path.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, "single molecule"):
            site_coordinates(self.path)


if __name__ == "__main__":
    unittest.main()
