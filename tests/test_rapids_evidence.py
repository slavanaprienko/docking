"""Check the selection, aggregate evidence and inference archive without molecular data."""

from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest

from research.rapids import verify
from research.rapids.validation import freeze
from research.tributary.kit import load
from research.tributary.snapshot import snapshot

E = verify.EVIDENCE
ROOT = verify.ROOT


class Study(unittest.TestCase):
    def test_only_one_model_and_no_inputs(self):
        names = freeze.FILES
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual([x for x in names if x.endswith(".json")], [freeze.MODEL])
        self.assertEqual([x for x in names if x.startswith("bin/")], ["bin/jade"])
        for name in names:
            self.assertNotIn("..", Path(name).parts)
            self.assertFalse(name.endswith((".sdf", ".pdb", ".zip", ".csv", ".npz")))
            self.assertNotIn("evidence/", name)

    @unittest.skipUnless((E / "folds.json").exists(), "No measured folds")
    def test_pairing_and_intervals(self):
        report = load(E / "folds.json")
        verify.folds(report)
        report["paired"]["cross"]["rank to shift"]["gains"] += 1
        with self.assertRaisesRegex(ValueError, "rank to shift"):
            verify.folds(report)
        counts = report["counts"]["profiles"]["cross"][0]
        counts[next(iter(counts))] += 1
        with self.assertRaisesRegex(ValueError, "joint counts"):
            verify.folds(report)

    @unittest.skipUnless((E / "training.json").exists(), "No final fit")
    def test_no_model_or_selection_substitution(self):
        self.assertEqual(len(verify.model(ROOT, E)), 64)
        raw = {p: (ROOT / p).read_bytes() for p in freeze.FILES}
        fit, decision = load(E / "training.json"), load(E / "selection.json")
        with self.assertRaisesRegex(ValueError, "unqualified"):
            freeze.verify_input(raw, dict(decision, improvement=0.049), fit)
        # A model whose numbers agree but whose serialized bytes changed.
        raw[freeze.MODEL] += b"\n"
        with self.assertRaisesRegex(ValueError, "unqualified"):
            freeze.verify_input(raw, decision, fit)

    @unittest.skipUnless((E / "freeze.json").exists(), "No frozen candidate")
    def test_archive_and_digests(self):
        expected = load(E / "freeze.json")
        data = snapshot(expected, freeze.FILES)
        with TemporaryDirectory() as d:
            path = Path(d) / "artifact"
            # The full downloads and shallow checkouts omit the original Git object.
            if (
                shutil.which("git")
                and subprocess.run(
                    ["git", "cat-file", "-e", expected["commit"] + "^{commit}"],
                    cwd=ROOT,
                    capture_output=True,
                ).returncode
                == 0
            ):
                self.assertEqual(freeze.archive(path, expected["commit"]), expected)
                self.assertEqual((path / "jade.tar").read_bytes(), data)
                with self.assertRaises(FileExistsError):
                    freeze.archive(path, expected["commit"])
            else:
                path.mkdir()
                (path / "jade.tar").write_bytes(data)
            with tarfile.open(path / "jade.tar") as tar:
                self.assertEqual(tar.getnames(), sorted(freeze.FILES))
                self.assertTrue(all(m.isfile() for m in tar))
                self.assertEqual(tar.getmember("bin/jade").mode, 0o755)

    def test_frozen_runtime_rejects_any_changed_digest(self):
        record = load(E / "freeze.json")
        for k in ("docking/__init__.py", "docking/rapids/jade.json", "bin/jade"):
            altered = {**record, "files": {**record["files"], k: "0" * 64}}
            with self.assertRaisesRegex(ValueError, "Changed evaluation file"):
                snapshot(altered, freeze.FILES)
        with self.assertRaisesRegex(ValueError, "Reconstructed archive"):
            snapshot(dict(record, archive_sha256="0" * 64), freeze.FILES)

    @unittest.skipUnless((E / "validation.json").exists(), "No validation report")
    def test_validation_recounts(self):
        candidate = verify.model(ROOT, E)
        verify.validation(E, candidate)
        with self.assertRaisesRegex(ValueError, "validation command"):
            verify.validation(E, "a different fit")

    def test_reported_results(self):
        from research.rapids.tables import release_table, tables

        verify.release(E)
        overview = (ROOT / "research/rapids/RESULTS.md").read_text()
        guide = (E.parent / "README.md").read_text()
        self.assertIn(tables(brief=True), overview)
        self.assertIn(tables(), guide)
        self.assertIn(release_table(), guide)

    def test_pool_bound_is_for_the_same_search_and_data(self):
        scorecard = load(E / "folds.json")
        coverage = load(E / "coverage.json")
        record = load(E / "bounds.json")
        self.assertEqual(
            verify.bounds(record, coverage, scorecard)["cross"], (1213, 1675)
        )
        record["summary"]["two"]["cross"]["geometry"] += 1
        with self.assertRaisesRegex(ValueError, "candidate coverage"):
            verify.bounds(record, coverage, scorecard)
        record["inputs"]["first"]["labels"] = "other"
        with self.assertRaisesRegex(ValueError, "identity"):
            verify.bounds(record, coverage, scorecard)
