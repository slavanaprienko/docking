import math
import unittest

from site_coverage import box_rmsd_lower_bound, summarize


def case(key, points, ranks=()):
    return {
        "key": key,
        "sites": [{"rank": 1, "center_A": [0, 0, 0]}],
        "references_A": [points],
        "candidate_count": 12,
        "recovery_ranks": list(ranks),
    }


class SiteCoverageTests(unittest.TestCase):
    def test_bound_is_rms_euclidean_distance_to_cube(self):
        reference = [[0, -1, 1], [4, -5, 1], [0, 0, 2]]
        self.assertAlmostEqual(box_rmsd_lower_bound(reference, [0, 0, 0], 1), math.sqrt(26 / 3))

    def test_best_pair_uses_one_reference_and_one_site(self):
        entry = case("multiple", [[0, 0, 0], [10, 0, 0]])
        entry["sites"].append({"rank": 2, "center_A": [10, 0, 0]})
        entry["references_A"].append([[10, 1, 0], [9, 0, 0]])
        result = summarize({"box_size_A": 2, "cases": [entry]})["cases"][0]["nominal"]
        self.assertEqual(result, {"rmsd_lower_bound_A": 0, "site_rank": 2, "reference_index": 2})

        entry["references_A"].pop()
        result = summarize({"box_size_A": 2, "cases": [entry]})["cases"][0]["nominal"]
        self.assertAlmostEqual(result["rmsd_lower_bound_A"], 9 / math.sqrt(2))

    def test_tolerance_can_change_threshold_coverage_and_exact_containment(self):
        panel = {"box_size_A": 2, "box_tolerance_A": 0.1, "cases": [
            case("near_threshold", [[3, 0, 0]], [9]),
            case("near_face", [[-1.05, 0, 0]]),
        ]}
        report = summarize(panel)
        threshold_case = report["cases"][0]
        self.assertEqual(threshold_case["nominal"]["rmsd_lower_bound_A"], 2)
        self.assertAlmostEqual(threshold_case["effective"]["rmsd_lower_bound_A"], 1.9)
        self.assertEqual(threshold_case["outcome"], "recovered_in_top_k")
        self.assertEqual(report["totals"]["nominally_contained"], 0)
        self.assertEqual(report["totals"]["contained_with_tolerance"], 1)

    def test_candidate_and_top_nine_recovery_are_counted_separately(self):
        panel = {"box_size_A": 2, "cases": [
            case("exact_threshold", [[3, 0, 0]]),
            case("unrecovered", [[0, 0, 0]]),
            case("late", [[0, 0, 0]], [12, 10]),
            case("top_nine", [[0, 0, 0]], [9]),
            case("inconsistent", [[4, 0, 0]], [1]),
        ]}
        report = summarize(panel)
        self.assertEqual(report["outcomes"], {
            "geometrically_excluded": ["exact_threshold"],
            "miss_within_geometric_bound": ["unrecovered"],
            "recovered_below_top_k": ["late"],
            "recovered_in_top_k": ["top_nine"],
            "inconsistent_recovery": ["inconsistent"],
        })
        self.assertEqual(report["totals"]["below_threshold_bound"], 3)
        self.assertEqual(report["totals"]["candidate_recovery"], 3)
        self.assertEqual(report["totals"]["top_k_recovery"], 2)
        self.assertEqual(report["cases"][2]["first_recovery_rank"], 10)

    def test_invalid_data_reports_case_key(self):
        with self.assertRaisesRegex(ValueError, "bad: recovery ranks"):
            summarize({"box_size_A": 2, "cases": [case("bad", [[0, 0, 0]], [13])]})
        with self.assertRaisesRegex(ValueError, "bad: reference heavy atom"):
            summarize({"box_size_A": 2, "cases": [case("bad", [[0, math.nan, 0]])]})

    def test_references_must_have_equal_heavy_atom_counts(self):
        entry = case("partial", [[0, 0, 0], [10, 0, 0]])
        entry["references_A"].append([[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "partial: all references.*heavy-atom count"):
            summarize({"box_size_A": 2, "cases": [entry]})


if __name__ == "__main__":
    unittest.main()
