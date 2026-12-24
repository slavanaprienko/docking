"""The rectangular pocket is the sole channel for earlier ligand information."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np

from docking.cli import main
from docking.receptor import cocrystal_sites, separate_site
from docking.site import cocrystal_coordinates, point_box
from . import passage, sounder
from .profiles import PROFILES

ROOT = Path(__file__).resolve().parents[2]
RECEPTOR = ROOT / "benchmarks/structures/3PTB.cif"


class BoxFeatures(unittest.TestCase):
    def test_passage_checks_every_weight_archive(self):
        root = ROOT / "benchmarks/weights/refinement"
        for ensemble in (False, True):
            selector = passage.load(root, ensemble=ensemble)
            self.assertEqual(selector.ensemble, ensemble)
            self.assertEqual(selector.rule.corrected_vote, float(ensemble))
            self.assertEqual(selector.rule.move, ensemble)
            self.assertEqual(len(selector.models.forests), 1)
            self.assertEqual(len(selector.models.graphs), 1)
            self.assertEqual(len(selector.motion), int(selector.rule.move))
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for label in selector.hashes:
                    key = label + ".npz"
                    (folder / key).write_bytes((root / key).read_bytes())
                for label in selector.hashes:
                    path = folder / (label + ".npz")
                    initial = path.read_bytes()
                    path.write_bytes(initial[:-4])
                    with self.assertRaises(ValueError):
                        passage.load(folder, ensemble=ensemble)
                    path.write_bytes(initial)

    def test_region_is_relative_and_axis_equivariant(self):
        xyz = np.random.default_rng(17).normal(size=(29, 12, 3))
        center, width = np.array([1.0, 2.0, 3.0]), np.array([25.0, 18.0, 20.0])
        moved = xyz + [5.0, -4.0, 20.0]
        expected = sounder.region(xyz, center, width)
        observed = sounder.region(moved[..., ::-1], (center + [5.0, -4.0, 20.0])[::-1], width[::-1])
        np.testing.assert_allclose(observed, expected, atol=1.0e-10)
        for invalid in ([10.0, 10.0], [10.0, 0.0, 10.0], [np.nan, 1.0, 1.0]):
            with self.assertRaises(ValueError):
                sounder.region(xyz, center, invalid)

    def test_support_follows_correspondence_and_excludes_self(self):
        x = np.random.default_rng(5).normal(size=(19, 8, 3))
        other = np.arange(6)
        z = np.array([6, 6, 7, 8, 6, 6, 9, 16])
        expected = sounder.support(x, other, z)
        reverse = np.arange(len(x))[::-1]
        aligned = sounder.support(x[reverse, ::-1], reverse[other], z[::-1])
        np.testing.assert_allclose(expected, aligned[reverse], atol=1.0e-6)
        single = sounder.support(x[:1], np.array([0]), z)
        np.testing.assert_array_equal(single, 0.0)

    def test_selection_removes_only_the_marker(self):
        original = RECEPTOR.read_bytes()
        with TemporaryDirectory() as tmp:
            other = Path(tmp) / "protein.cif"
            positions = separate_site(RECEPTOR, "A:1", other)
            np.testing.assert_allclose(positions, cocrystal_coordinates(RECEPTOR, "C"))
            block = gemmi.cif.read_file(str(other)).sole_block()
            self.assertLessEqual(set(block.get_mmcif_category_names()), {"_entity_poly.", "_atom_site."})
            self.assertEqual(len(cocrystal_sites(block, "B")), 1)  # retain separate Ca ion
            with self.assertRaises(ValueError):
                cocrystal_sites(block, "C")
            with self.assertRaises(ValueError):
                separate_site(RECEPTOR, "C", RECEPTOR)
            self.assertEqual(RECEPTOR.read_bytes(), original)

    @unittest.skipUnless(
        (ROOT / "build/docking-pose-archive").exists() and any((ROOT / "build").glob("libdocking-rigid.*")),
        "Build native CPU targets",
    )
    def test_cocrystal_and_explicit_box_are_interchangeable(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            altered = tmp / "alternative.cif"
            doc = gemmi.cif.read_file(str(RECEPTOR))
            for site in doc.sole_block().find(
                "_atom_site.", ("label_asym_id", "label_atom_id", "type_symbol", "Cartn_x")
            ):
                if site.str(0) == "C" and site.str(1) == "C1":
                    # An interior atom changes position and becomes a metal.
                    # Neither detail is encoded in the box.
                    site[2], site[3] = "ZN", "-1.5"
            doc.write_file(str(altered))
            box = point_box(cocrystal_coordinates(RECEPTOR, "C"))
            self.assertEqual(box, point_box(cocrystal_coordinates(altered, "C")))
            protein = tmp / "stripped.cif"
            separate_site(RECEPTOR, "C", protein)
            explicit = ["--center", *map(str, box[0]), "--size", *map(str, box[1])]
            marker = ["--cocrystal-instance", "C", "--box-only"]
            # A separate file can have completely different chemistry, as
            # long as it specifies the same rectangular pocket.
            site = tmp / "markers.pdb"
            points = cocrystal_coordinates(RECEPTOR, "C")
            site.write_text(
                "".join(
                    f"HETATM{i:5d}  O{i:<2} X01 B   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O\n"
                    for i, (x, y, z) in enumerate(points, 1)
                )
                + "END\n"
            )

            def run(model, label, source, flags):
                out = tmp / (model + label)
                args = [
                    "cpu",
                    "--receptor",
                    str(source),
                    "--chain",
                    "A",
                    "--profile",
                    model,
                    "--smiles",
                    "NC(=N)c1ccccc1",
                    "--threads",
                    "1",
                    "--modes",
                    "9",
                    "--out-dir",
                    str(out),
                    *flags,
                ]
                with redirect_stdout(StringIO()):
                    self.assertEqual(main(args), 0)
                report = json.loads((out / "run.json").read_text())
                self.assertEqual(report["docked"], 1)
                self.assertTrue(report["box_only"])
                self.assertFalse(report["rosette"] or report["site_extra"] or report["quay"])
                self.assertEqual((report["center"], report["size"]), box)
                self.assertFalse((out / "prepared/site-field.txt").exists())
                self.assertFalse((out / "prepared/conditioned").exists())
                return (out / "poses/ligand-1-poses.sdf").read_bytes()

            for profile in PROFILES:
                with self.subTest(profile=profile):
                    plain = run(profile, "box", protein, explicit)
                    self.assertEqual(plain, run(profile, "known", RECEPTOR, marker))
                    self.assertEqual(plain, run(profile, "changed", altered, marker))
                    self.assertEqual(
                        plain, run(profile, "external", protein, ["--site", str(site), "--box-only"])
                    )
            self.assertEqual(plain, run(profile, "flag", protein, [*explicit, "--box-only"]))
