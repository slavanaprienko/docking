import unittest

import numpy as np

from paired_human_pose import ARMS, exact_mcnemar, paired_report, score_pair


def outcomes(*distances):
    return {"first": bool(distances and distances[0] < 2), "top9": any(value < 2 for value in distances),
            "modes": len(distances), "rmsd_A": distances}


def row(number, panel, available=True):
    native, vina = (outcomes(1.0, 3.0), outcomes(2.0)) if available else (outcomes(), outcomes())
    return {
        "id": f"case{number}", "panel": panel, "accession": f"accession{number}",
        "site": [1, 2, 3] if available else None,
        "arms": {**{arm: native for arm in ARMS}, "vina": vina},
    }


class HumanPoseComparisonTests(unittest.TestCase):
    def test_exact_mcnemar_discordances(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(3, 3), 1.0)
        self.assertAlmostEqual(exact_mcnemar(7, 1), 0.0703125)

    def test_paired_interval_preserves_pairs(self):
        rows = [row(1, "holo"), row(2, "known", available=False)]
        draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
        result = score_pair(rows, "thorough", "first", draws)
        self.assertEqual(result["both_hit"], 0)
        self.assertEqual(result["both_miss"], 1)
        self.assertEqual(result["native_only"], 1)
        self.assertEqual(result["vina_only"], 0)
        self.assertEqual(result["difference_pp"], 50.0)
        np.testing.assert_allclose(result["paired_bootstrap_95_ci_pp"], [3.75, 96.25])

    def test_missing_site_is_a_paired_miss_and_profiles_are_distinct(self):
        holo = [row(i, "holo") for i in range(38)]
        known = [row(i, "known") for i in range(38, 59)]
        predicted = [row(i, "predicted", available=i < 58) for i in range(38, 59)]
        predicted[0]["arms"]["iterative"] = outcomes(2.0)
        result = paired_report(holo, known + predicted, 100)
        arms = result["holo_plus_predicted_apo"]["arms"]
        self.assertEqual(result["holo_plus_predicted_apo"]["missing_site_both_miss"], ["case58"])
        self.assertEqual(arms["default"]["first"]["paired_accessions"], 59)
        self.assertEqual(arms["default"]["first"]["native_hits"], 58)
        self.assertEqual(arms["iterative"]["first"]["native_hits"], 57)
        self.assertEqual(arms["iterative"]["first"]["both_miss"], 2)

    def test_overlapping_accession_rejected(self):
        holo = [row(i, "holo") for i in range(38)]
        known = [row(i, "known") for i in range(37, 58)]
        predicted = [row(i, "predicted", available=i < 57) for i in range(37, 58)]
        with self.assertRaisesRegex(ValueError, "distinct holo"):
            paired_report(holo, known + predicted, 10)


if __name__ == "__main__":
    unittest.main()
