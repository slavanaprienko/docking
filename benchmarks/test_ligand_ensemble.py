"""Check fixed ensemble weights, training-only chemistry and optional native ranks."""

from contextlib import redirect_stderr
import csv
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.stats import rankdata

if __package__:
    from .ligand_ensemble import fit_ensemble, fit_prepared, main, prepare_features
else:
    from ligand_ensemble import fit_ensemble, fit_prepared, main, prepare_features


class LigandEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.train = ["c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "CCO"] * 12
        self.labels = [1, 1, 0, 0] * 12
        self.query = ["c1ccccc1", "C1CCCCC1", "CCO"]

    def test_fixed_weights_and_unlabeled_native_ranks(self):
        model = fit_ensemble(self.train, self.labels)
        scored = model.predict(self.query, [-9., None, -3.])
        ranks = [(rankdata(arm) - .5) / 3
                 for arm in (scored.morgan, scored.nearest_active, scored.nonlinear)]
        ligand = .50 * ranks[0] + .25 * ranks[1] + .25 * ranks[2]
        np.testing.assert_array_equal(scored.ligand, ligand)
        self.assertEqual(scored.nearest_active[0], 1.)
        self.assertLess(scored.nearest_active[1], 1.)
        np.testing.assert_array_equal(scored.ligand_native,
                                      [.80 * ligand[0] + .15, ligand[1], .80 * ligand[2] + .05])
        without_energy = model.predict(self.query)
        np.testing.assert_array_equal(without_energy.ligand, scored.ligand)
        np.testing.assert_array_equal(without_energy.ligand_native, scored.ligand)

    def test_prepared_features_match_independent_inference(self):
        combined = prepare_features(self.train + self.query)
        train = combined.subset(slice(None, len(self.train)))
        query = combined.subset(slice(len(self.train), None))
        first = fit_prepared(train, self.labels).predict_prepared(query, [-8., -4., -6.])
        second = fit_ensemble(self.train, self.labels).predict(self.query, [-8., -4., -6.])
        for field in ("morgan", "nearest_active", "nonlinear", "ligand", "ligand_native"):
            np.testing.assert_array_equal(getattr(first, field), getattr(second, field))

    def test_single_class_has_finite_chemistry_fallback(self):
        model = fit_ensemble(["CCO", "C1CCCCC1"], [0, 0])
        scores = model.predict(self.query)
        np.testing.assert_array_equal(scores.ligand, np.full(3, .5))
        np.testing.assert_array_equal(scores.ligand_native, scores.ligand)
        self.assertEqual(model.predict([]).ligand.shape, (0,))

    def test_reject_misaligned_native_energy(self):
        model = fit_ensemble(["CCO", "C1CCCCC1"], [0, 1])
        with self.assertRaisesRegex(ValueError, "one finite native energy"):
            model.predict(self.query, [-8., -4.])


class LigandEnsembleCLITests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.train = folder / "train.tsv"
        self.library = folder / "library.tsv"
        self.output = folder / "ranked.tsv"
        self.train.write_text("id\tsmiles\tactive\na\tCCO\t1\nb\tC1CCCCC1\t0\n")
        self.library.write_text("id\tsmiles\nn\tCCN\nf\tCCF\n")

    def run_cli(self, *args):
        main(["--train", str(self.train), "--library", str(self.library),
              "--out", str(self.output), *args])

    def read_output(self):
        with self.output.open(newline="") as stream:
            table = csv.DictReader(stream, delimiter="\t")
            self.assertEqual(table.fieldnames, [
                "rank", "id", "smiles", "ligand_score", "ligand_native_score", "native_energy",
                "morgan_score", "nearest_active_tanimoto", "nonlinear_score", "training_overlap",
            ])
            return list(table)

    def check_error(self, error, *args):
        details = StringIO()
        with redirect_stderr(details), self.assertRaises(SystemExit) as raised:
            self.run_cli(*args)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(error, details.getvalue())
        self.assertFalse(self.output.exists())

    def test_default_ranking_ties_are_neutral_and_stable(self):
        self.library.write_text("id\tsmiles\nz\tCCN\na\tCCN\n")
        self.run_cli()
        rows = self.read_output()
        expected = sorted(("z", "a"), key=lambda key: hashlib.sha256(
            f"fixed-dock-ligand-ensemble-v1:{key}".encode()).digest())
        self.assertEqual([row["id"] for row in rows], expected)
        self.assertEqual([row["rank"] for row in rows], ["1", "2"])
        self.assertTrue(all(row["ligand_score"] == row["ligand_native_score"] for row in rows))
        self.assertTrue(all(row["native_energy"] == "" for row in rows))
        self.output.unlink()
        self.library.write_text("id\tsmiles\na\tCCN\nz\tCCN\n")
        self.run_cli()
        self.assertEqual(self.read_output(), rows)

    def test_optional_native_energy_and_lower_is_better(self):
        self.library.write_text("id\tsmiles\tnative_energy\nweak\tCCN\t-2\n"
                                "strong\tCCN\t-12\nmissing\tCCN\tNA\n")
        self.run_cli("--rank-by", "ligand_native")
        rows = self.read_output()
        self.assertEqual([row["id"] for row in rows], ["strong", "missing", "weak"])
        self.assertEqual([row["native_energy"] for row in rows], ["-12.0", "", "-2.0"])
        self.assertEqual(rows[1]["ligand_native_score"], rows[1]["ligand_score"])
        self.assertEqual(len({row["ligand_score"] for row in rows}), 1)

    def test_overlap_uses_chemical_identity_and_requires_explicit_permission(self):
        self.library.write_text("id\tsmiles\nquery\tOCC\n")
        self.check_error("match a training compound", "--rank-by", "ligand")
        details = StringIO()
        with redirect_stderr(details):
            self.run_cli("--allow-training-overlap")
        self.assertIn("warning", details.getvalue())
        self.assertEqual(self.read_output()[0]["training_overlap"], "1")

    def test_distinct_stereoisomer_is_not_an_exact_match(self):
        self.train.write_text("id\tsmiles\tactive\na\tC[C@H](O)Cl\t1\nb\tC1CCCCC1\t0\n")
        self.library.write_text("id\tsmiles\nx\tC[C@@H](O)Cl\n")
        self.run_cli()
        self.assertEqual(self.read_output()[0]["training_overlap"], "0")

    def test_native_sort_requires_a_finite_energy(self):
        self.check_error("requires at least one finite library native_energy", "--rank-by", "ligand_native")
        self.library.write_text("id\tsmiles\tnative_energy\nx\tCCN\t\n")
        self.check_error("requires at least one finite library native_energy", "--rank-by", "ligand_native")

    def test_malformed_library_is_rejected(self):
        cases = [
            ("smiles\nCCN\n", "requires TSV columns"),
            ("id\tsmiles\tid\nx\tCCN\tx\n", "column names must be nonempty and unique"),
            ("id\tsmiles\n", "at least one compound"),
            ("id\tsmiles\nx\tCCN\nx\tCCF\n", "unique nonempty id"),
            ("id\tsmiles\n\tCCN\n", "unique nonempty id"),
            ("id\tsmiles\nx\n", "row does not match"),
            ("id\tsmiles\nx\tCCN\tmore\n", "row does not match"),
            ("id\tsmiles\nx\tCCN.Cl\n", "connected heavy-atom SMILES"),
            ("id\tsmiles\nx\tinvalid\n", "connected heavy-atom SMILES"),
            ("id\tsmiles\tnative_energy\nx\tCCN\tinf\n", "native_energy must be a finite number"),
            ("id\tsmiles\tnative_energy\nx\tCCN\tnan\n", "native_energy must be a finite number"),
            ("id\tsmiles\tnative_energy\nx\tCCN\tscore\n", "native_energy must be a finite number"),
        ]
        for content, error in cases:
            with self.subTest(content=content):
                self.library.write_text(content)
                self.check_error(error)

    def test_training_requires_valid_labels_of_both_classes(self):
        self.train.write_text("id\tsmiles\tactive\na\tCCO\t2\nb\tC1CCCCC1\t0\n")
        self.check_error("active must be 0 or 1")
        self.train.write_text("id\tsmiles\tactive\na\tCCO\t0\nb\tC1CCCCC1\t0\n")
        self.check_error("training requires both active classes")
        self.train.write_text("id\tsmiles\tactive\n")
        self.check_error("at least one compound")

    def test_existing_destination_is_preserved(self):
        self.output.write_text("keep this data\n")
        details = StringIO()
        with redirect_stderr(details), self.assertRaises(SystemExit) as raised:
            self.run_cli()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("output already exists", details.getvalue())
        self.assertEqual(self.output.read_text(), "keep this data\n")


if __name__ == "__main__":
    unittest.main()
