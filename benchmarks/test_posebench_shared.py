import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from posebench_shared import DATASETS, METHODS, evaluate, load_outputs


class PoseBenchSharedTests(unittest.TestCase):
    def make_outputs(self, root, changed_reference=False):
        for folder in DATASETS.values():
            for method, (fork, prefix, suffix) in METHODS.items():
                path = root / fork / "inference" / f"{prefix}_{folder}_{suffix}_1" / "bust_results.csv"
                path.parent.mkdir(parents=True)
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["mol_id", "rmsd", "inchi_crystal", "kabsch_rmsd"])
                    reference = "different" if changed_reference and method == "rfaa" else "identical"
                    writer.writerow(["LIG_1", "1.99", reference, "4.0"])
                    writer.writerow(["LIG_2", "" if method == "rfaa" else "2.0", "reference", "0.1"])
                    writer.writerow([method + "Only", "1", "other", "0"])

    def test_exact_intersection_and_strict_unaligned_threshold(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_outputs(root)
            result = evaluate(root)["astex"]
        self.assertEqual(result["observed_union_keys"], 5)
        self.assertEqual(result["shared_keys"], ["LIG_1", "LIG_2"])
        self.assertEqual(result["exact_matching_crystal_inchi"], 2)
        self.assertEqual(result["shared_keys_with_missing_rmsd"], ["LIG_2"])
        for method in result["methods"].values():
            self.assertEqual(method["original"]["keys"], 3)
            self.assertEqual(method["shared"]["percent_below_2"], 50)
            self.assertEqual(method["shared_numeric_only"]["percent_below_2"], 100)

    def test_disagreeing_reference_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_outputs(root, changed_reference=True)
            with self.assertRaisesRegex(ValueError, "crystal InChI mismatch"):
                evaluate(root)

    def test_duplicate_exact_key_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bust_results.csv"
            path.write_text("mol_id,rmsd,inchi_crystal\nsame,2.1,id\nsame,3.4,id\n")
            with self.assertRaisesRegex(ValueError, "duplicate mol_id"):
                load_outputs(path)


if __name__ == "__main__":
    unittest.main()
