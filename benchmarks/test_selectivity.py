import csv
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from selectivity import METHODS, TIE_NAMESPACE, rank_targets, read_matrix, write_ranks


class SelectivityTests(unittest.TestCase):
    def test_lower_scores_and_negative_margins_rank_first(self):
        ids = ["broad", "selective", "weak"]
        targets = ["focal", "counterA", "counterB", "counterC"]
        energies = [[-10, -11, -13, -12], [-8, -2, -3, -4], [-1, -2, -3, -5]]
        ranked = rank_targets(ids, targets, energies)["focal"]
        self.assertEqual(ranked["raw"][0], "broad")
        for method in METHODS[1:]:
            self.assertEqual(ranked[method][0], "selective")

    def test_exact_midrank_ties_use_focal_energy_then_neutral_hash(self):
        ids = ["later", "earlier", "equal"]
        targets = ["target", "other"]
        energies = [[-2, -2], [-3, -3], [-3, -3]]
        ranked = rank_targets(ids, targets, energies)["target"]
        def neutral(compound):
            return hashlib.sha256(f"{TIE_NAMESPACE}:target:{compound}".encode()).hexdigest()
        focal_order = sorted(["earlier", "equal"], key=neutral) + ["later"]
        self.assertEqual(ranked["raw"], focal_order)
        self.assertEqual(ranked["percentile_margin"], focal_order)
        self.assertEqual(ranked["mean_margin"], sorted(ids, key=neutral))
        self.assertEqual(ranked["median_margin"], sorted(ids, key=neutral))
        reverse = rank_targets(ids[::-1], targets, energies[::-1])["target"]
        self.assertEqual(ranked, reverse)

    def test_shared_target_offsets_leave_each_order_unchanged(self):
        ids = ["a", "b", "c", "d"]
        targets = ["x", "y", "z", "w"]
        scores = np.array([[-2, -5, -1, -2], [-4, -3, -6, -8],
                           [-5, -6, -2, -6], [-6, -1, -4, -1]])
        baseline = rank_targets(ids, targets, scores)
        self.assertEqual(baseline, rank_targets(ids, targets, scores + 10))
        column_shifted = rank_targets(ids, targets, scores + [10, -20, 30, 40])
        row_shifted = rank_targets(ids, targets, scores + np.array([4, 8, 16, 32])[:, None])
        for target in targets:
            for method in ("raw", "percentile_margin", "mean_margin"):
                self.assertEqual(baseline[target][method], column_shifted[target][method])
            for method in ("mean_margin", "median_margin"):
                self.assertEqual(baseline[target][method], row_shifted[target][method])

    def test_finite_extremes_do_not_collapse_energy_margin_ranks(self):
        max_float = sys.float_info.max
        scores = [[-max_float, max_float, max_float],
                  [-max_float, max_float / 2, max_float / 2],
                  [max_float, -max_float, -max_float]]
        ranked = rank_targets(["strong", "less_strong", "weak"], ["x", "y", "z"], scores)["x"]
        for method in ("mean_margin", "median_margin"):
            self.assertEqual(ranked[method], ["strong", "less_strong", "weak"])

    def test_tsv_validation(self):
        invalid = {
            "compound\tx\t x\na\t1\t2\n": "Duplicate column header",
            "compound\tx\ty\na\t1\t2\n a\t2\t3\n": "Duplicate compound ID",
            "compound\tx\ty\n\t1\t2\n": "Empty compound ID",
            "compound\tx\ty\na\t1\n": "Line 2",
            "compound\tx\ty\na\t1\t2\t3\n": "Line 2",
            "compound\tx\ty\na\t1\t\n": "must be numeric",
            "compound\tx\ty\na\t1\tNA\n": "must be numeric",
            "compound\tx\ty\na\t1\tnan\n": "must be finite",
            "compound\tx\ty\na\t1\t-inf\n": "must be finite",
            "compound\tx\ny\t1\n": "at least two target columns",
            "compound\tx\ty\n": "at least one compound",
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.tsv"
            for data, error in invalid.items():
                with self.subTest(data=data):
                    path.write_text(data)
                    with self.assertRaisesRegex(ValueError, error):
                        read_matrix(path)

    def test_csv_has_all_target_method_ranks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "valid.tsv"
            path.write_text("compound_id\tx\ty\na\t-2\t3\nb\t1\t4\n")
            ordered = rank_targets(*read_matrix(path))
        stream = io.StringIO()
        write_ranks(stream, ordered)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 2 * 2 * len(METHODS))
        self.assertEqual(rows[0], {"target": "x", "method": "raw", "rank": "1", "compound_id": "a"})


if __name__ == "__main__":
    unittest.main()
