"""Frozen ligand-only scoring and campaign qualification checks."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from calibrate_pocket import ligand_model
from ligand_preparation import write_ccd
from pocket_campaign import digest, write_json
import pocket_screen_model as model


class PocketScreenTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.library = self.root / "library.cif"
        self.artifact = self.root / "model.json"
        self.output = self.root / "scores.tsv"
        self.controls = {}
        for n, (smiles, label) in enumerate((
            ("Oc1ccccc1", "active"), ("Nc1ccccc1", "active"), ("CCCCC", "inactive"), ("CCCCCCC", "decoy"),
            ("Oc1ccncc1", "active"), ("CCCCCC", "inactive")
        ), 1):
            m = Chem.AddHs(Chem.MolFromSmiles(smiles))
            rdDepictor.Compute2DCoords(m)
            path = write_ccd(m, self.root, n)
            self.controls[str(n)] = dict(path=str(path), sha256=digest(path),
                                         label=label, split="tune" if n < 5 else "test")
        test = [Path(self.controls[key]["path"]).read_text() for key in ("5", "6")]
        test[0] = test[0].replace("\nloop_", "\n_chem_comp.name\n;comment\ndata_in_text\n;\nloop_", 1)
        self.library.write_text("# prepared ligands\n" + "\n".join(test))
        self.native = self.root / "fixed-dock"
        self.native.write_text("native")
        self.prepare()

    def prepare(self, qualified=True, positives=1):
        recipe = self.root / "recipe.json"
        write_json(recipe, dict(schema=1, profiles=[], binary=str(self.native), binary_sha256=digest(self.native),
                                requirements=dict(test_actives=positives, test_negatives=1)))
        write_json(self.root / "report.json", dict(recipe_sha256=digest(recipe), qualified=qualified,
                                                  controls=self.controls))

    def test_training_does_not_open_test_files_or_use_test_labels(self):
        trained = model.fit_model(self.controls)
        self.controls["5"].update(path="missing.cif", label="inactive")
        reversed_controls = dict(reversed(list(self.controls.items())))
        self.assertEqual(model.fit_model(reversed_controls), trained)
        self.assertEqual([r["id"] for r in trained["references"]], ["1", "2", "3", "4"])
        with self.assertRaisesRegex(ValueError, "duplicate tuning"):
            model.fit_model(dict(self.controls, extra=self.controls["2"]))
        with self.assertRaisesRegex(ValueError, "active and negative"):
            model.fit_model({"1": self.controls["1"]})

    def test_kernel_matches_direct_bit_pair_calculation(self):
        mols = [ligand_model(Path(r["path"]))[0] for r in self.controls.values()]
        f = model._features(mols)
        center, scale = f[1].mean(axis=0), np.maximum(1., f[1].std(axis=0))
        gram = model._kernel(f, f, center, scale)
        for i in range(len(mols)):
            for j in range(len(mols)):
                expected = np.exp(-np.sum(((f[1][i] - f[1][j]) / scale) ** 2) / 20)
                for k, fp in enumerate(f[0]):
                    a, b = set(fp[i].GetOnBits()), set(fp[j].GetOnBits())
                    expected += len(a & b) / len(a | b)
                    if k == 0:
                        pairs = lambda bits: {(u, v) for u in bits for v in bits if u < v}
                        x, y = pairs(a), pairs(b)
                        expected += len(x & y) / np.sqrt(len(x) * len(y))
                self.assertAlmostEqual(gram[i, j], expected / 6, places=13)

    def test_frozen_model_and_multi_block_library(self):
        trained = model.fit_bundle(self.root, self.artifact)
        self.assertTrue(trained["qualified"])
        self.assertEqual(trained["qualification"], dict(auroc=1., early_enrichment=2., actives=1, negatives=1))
        other = self.root / "copy.json"
        model.fit_bundle(self.root, other)
        self.assertEqual(self.artifact.read_bytes(), other.read_bytes())
        fitted = model.load_model(self.root, self.artifact)
        with patch.object(model, "BATCH", 1):
            model.score_library(fitted, self.library, self.output)
        with self.output.open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([r["ligand"] for r in rows], ["candidate_5", "candidate_6"])
        self.assertEqual([r["index"] for r in rows], ["1", "2"])
        self.assertEqual([r["heavy_atoms"] for r in rows], ["7", "6"])
        held = [ligand_model(Path(self.controls[i]["path"]))[0] for i in ("5", "6")]
        np.testing.assert_allclose([float(r["ligand_only_score"]) for r in rows],
                                   model.score_model(trained, held), atol=1.e-12)
        with self.assertRaises(FileExistsError):
            model.score_library(fitted, self.library, self.output)

    def test_campaign_and_ligand_checks_are_both_required(self):
        self.prepare(qualified=False)
        with self.assertRaisesRegex(ValueError, "successful pocket qualification"):
            model.fit_bundle(self.root, self.artifact)
        self.prepare(positives=2)
        result = model.fit_bundle(self.root, self.artifact)
        self.assertFalse(result["qualified"])
        self.assertFalse(result["checks"]["enough_test_actives"])
        with self.assertRaisesRegex(ValueError, "failed held-out assay"):
            model.load_model(self.root, self.artifact)
        self.prepare()
        with self.assertRaisesRegex(ValueError, "different campaign recipe"):
            model.load_model(self.root, self.artifact)

    def test_shortlist_diversifies_only_the_twice_budget_prefix(self):
        smiles = ("Oc1ccccc1", "Nc1ccccc1", "Cc1ccccc1", "c1ccncc1", "O=Cc1ccccc1", "CCCC", "c1ccsc1")
        candidates = []
        for i, s in enumerate(smiles, 1):
            molecule = Chem.MolFromSmiles(s)
            molecule.SetProp("_Name", f"s{i}")
            candidates.append((i, molecule, 1. - i / 10))
        with patch.object(model, "_scored_library", return_value=iter(candidates)):
            model.score_shortlist(None, self.library, self.output, 3)
        with self.output.open() as stream:
            picks = list(csv.DictReader(stream, delimiter="\t"))
        self.assertEqual([r["index"] for r in picks], ["1", "4", "6"])
        self.assertEqual([r["rank"] for r in picks], ["1", "2", "3"])
        with patch.object(model, "_scored_library", return_value=iter(candidates[:3])):
            fallback = list(model._shortlist_rows(None, self.library, 3))
        self.assertEqual([r[1] for r in fallback], [1, 2, 3])

    def test_stale_inputs_and_changed_model_are_rejected(self):
        for key in ("1", "5"):
            row = self.controls[key]
            row["sha256"] = "wrong"
            self.prepare()
            with self.assertRaisesRegex(ValueError, "Changed .* ligand"):
                model.fit_bundle(self.root, self.artifact)
            row["sha256"] = digest(row["path"])
        self.prepare()
        model.fit_bundle(self.root, self.artifact)
        self.controls["5"]["label"] = "inactive"
        self.prepare()
        with self.assertRaisesRegex(ValueError, "controls differ"):
            model.load_model(self.root, self.artifact)
        saved = json.loads(self.artifact.read_text())
        saved["coefficients"][1] += 1.
        write_json(self.artifact, saved)
        with self.assertRaisesRegex(ValueError, "Changed ligand-only model"):
            model.load_model(self.root, self.artifact)

    def test_bad_library_leaves_no_partial_scores(self):
        frozen = model.fit_model(self.controls)
        self.library.write_text(self.library.read_text() + "\ndata_missing_ligand\n")
        with patch.object(model, "BATCH", 1), self.assertRaises((ValueError, RuntimeError)):
            model.score_library(frozen, self.library, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_name("scores.tsv.partial").exists())


if __name__ == "__main__":
    unittest.main()
