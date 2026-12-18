"""Regression checks for qualification and reproducible library screening."""

from argparse import Namespace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rdkit import Chem

from pocket_campaign import Profile, digest, evaluate, load_controls, screen, validate_recipe, write_json
from pocket_campaign_panel import panel_summary


class PocketCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root / "pocket"
        self.bundle.mkdir()
        self.args = Namespace(bundle=self.bundle, output=self.root / "screen", library=self.root / "library.cif")
        self.native = self.root / "fixed-dock"
        self.native.write_text("binary")

    def prepare_fixture(self, qualified):
        profiles = []
        for name, center, spread in (("closed", 0., 1.), ("open", 10., 2.)):
            receptor = self.bundle / f"{name}.cif"
            receptor.write_text(name)
            weights = self.bundle / f"{name}.fdweights"
            weights.write_text(name)
            profiles.append(dict(name=name, pocket=dict(receptor=str(receptor)), weights=str(weights),
                                 receptor_sha256=digest(receptor), weights_sha256=digest(weights),
                                 normalizer=dict(center=18, intercept=center, slope=0., spread=spread)))
        recipe = self.bundle / "recipe.json"
        write_json(recipe, dict(schema=1, binary=str(self.native), binary_sha256=digest(self.native),
                                profiles=profiles, starts=72, box_restart=24, seeds=[81], threads=1))
        write_json(self.bundle / "report.json", dict(qualified=qualified, recipe_sha256=digest(recipe)))

    def test_unqualified_pocket_cannot_open_library(self):
        self.prepare_fixture(False)
        with patch("pocket_campaign.batch_scores") as batch, self.assertRaisesRegex(ValueError, "qualification"):
            screen(self.args)
        batch.assert_not_called()
        self.assertFalse(self.args.output.exists())

    def test_changed_maps_input_invalidates_qualification(self):
        self.prepare_fixture(True)
        (self.bundle / "open.fdweights").write_text("changed")
        with patch("pocket_campaign.batch_scores") as batch, self.assertRaisesRegex(ValueError, "weights changed"):
            screen(self.args)
        batch.assert_not_called()
        self.assertFalse(self.args.output.exists())

    def test_changed_water_sites_invalidate_qualification(self):
        self.prepare_fixture(True)
        sites = self.bundle / "sites.waters"
        sites.write_text("FDWATER1\n1 2 3 0.5 0\n")
        recipe_path = self.bundle / "recipe.json"
        recipe = json.loads(recipe_path.read_text())
        candidate = recipe["profiles"][0]
        candidate["pocket"]["water_sites"] = str(sites)
        candidate["water_sites_sha256"] = digest(sites)
        write_json(recipe_path, recipe)
        write_json(self.bundle / "report.json", dict(qualified=True, recipe_sha256=digest(recipe_path)))
        validate_recipe(self.bundle)
        sites.write_text("FDWATER1\n1 2 3 0.2 0\n")
        with patch("pocket_campaign.batch_scores") as batch, self.assertRaisesRegex(ValueError, "hydration sites changed"):
            screen(self.args)
        batch.assert_not_called()
        self.assertFalse(self.args.output.exists())

    def test_changed_contact_triplets_invalidate_qualification(self):
        self.prepare_fixture(True)
        triplets = self.bundle / "training.triplets"
        triplets.write_text("FDTRIPLET1\n")
        recipe_path = self.bundle / "recipe.json"
        recipe = json.loads(recipe_path.read_text())
        candidate = recipe["profiles"][0]
        candidate["pocket"]["contact_triplets"] = str(triplets)
        candidate["contact_triplets_sha256"] = digest(triplets)
        write_json(recipe_path, recipe)
        write_json(self.bundle / "report.json", dict(qualified=True, recipe_sha256=digest(recipe_path)))
        validate_recipe(self.bundle)
        triplets.write_text("changed\n")
        with patch("pocket_campaign.batch_scores") as batch, self.assertRaisesRegex(ValueError, "contact triplets changed"):
            screen(self.args)
        batch.assert_not_called()

    def test_screen_combines_calibrated_scores_in_library_order(self):
        self.prepare_fixture(True)

        def score(_args, _pocket, _weights, _cache, source, destination):
            self.assertEqual(source, self.args.library)
            values = (-2., -3.) if destination.stem == "closed" else (-16., -12.)
            with destination.open("w") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(["index", "ligand", "heavy_atoms", "score"])
                for i, value in enumerate(values, 1):
                    writer.writerow([i, f"ligand-{i}", 18, value])

        with patch("pocket_campaign.batch_scores", side_effect=score):
            screen(self.args)
        with (self.args.output / "scores.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([row["ligand"] for row in rows], ["ligand-1", "ligand-2"])
        self.assertEqual([row["best_profile"] for row in rows], ["open", "closed"])
        self.assertEqual([float(row["calibrated_score"]) for row in rows], [3., 3.])

    def test_compound_calibration_changes_screening_without_changing_pose_ranking(self):
        pose_scale = dict(center=18, intercept=0., slope=0., spread=1.)
        compound_scale = dict(pose_scale, slope=1.)
        profiles = {"closed": Profile("closed", None, self.native, pose_scale, compound_scale)}
        correct = dict(heavy=25, energy=-6., rmsd=1., recall=1., required=True, severe_clashes=0,
                       anchor_recall=None)
        wrong = dict(correct, energy=-5., rmsd=3.)
        poses = {"closed": {("ligand", 81): [correct, wrong]}}
        assay = {"closed": {"active": (25, -6.), "negative": (18, -5.)}}
        controls = {"active": dict(label="active", split="test"),
                    "negative": dict(label="negative", split="test")}
        requirements = dict(contact_recall=0.6, anchor_recall=0.5)
        calibrated = evaluate(("closed",), profiles, poses, assay, controls, "test", requirements)
        profiles["closed"].compound_normalizer = None
        legacy = evaluate(("closed",), profiles, poses, assay, controls, "test", requirements)
        self.assertEqual(calibrated["ranked_poses"], legacy["ranked_poses"])
        self.assertEqual(calibrated["pose_success"], 1.)
        self.assertEqual(calibrated["auroc"], 0.)
        self.assertEqual(legacy["auroc"], 1.)

    def test_active_scaffold_cannot_cross_tune_and_test(self):
        spec = dict(controls=[dict(id=name, ligand=name + ".cif", label="active", split=split)
                              for name, split in (("phenol", "tune"), ("toluene", "test"))])
        structures = [Chem.MolFromSmiles(s) for s in ("Oc1ccccc1", "Cc1ccccc1")]
        with patch("pocket_campaign.ligand_model", side_effect=[(graph, ()) for graph in structures]):
            with self.assertRaisesRegex(ValueError, "scaffold crosses"):
                load_controls(spec, self.root, {})

    def test_panel_means_give_each_target_equal_weight(self):
        def result(poses, hits):
            return dict(poses=poses, first_pose_success=hits, top9_under_2a=hits,
                        auroc=None, early_enrichment=None)

        rows = [
            dict(qualified=False, prepared=result(2, 2), equal_budget=result(2, 0)),
            dict(qualified=False, prepared=result(100, 10), equal_budget=result(100, 90)),
            dict(error="Missing crystal references"),
        ]
        summary = panel_summary(rows, registered=4)
        first = summary["endpoints"]["first_pose_success"]
        self.assertEqual(summary["registered"], 4)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(first["wins"], 1)
        self.assertEqual(first["losses"], 1)
        self.assertAlmostEqual(first["mean_gain"], 0.1)


if __name__ == "__main__":
    unittest.main()
