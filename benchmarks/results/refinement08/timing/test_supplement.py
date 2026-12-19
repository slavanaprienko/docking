"""Synthetic checks for the portable timing supplement."""

from dataclasses import replace
import unittest

if __package__:
    from . import publication as p, supplement as s
else:
    import publication as p
    import supplement as s


YES = (1,) * len(p.ENDPOINTS)
NO = (0,) * len(p.ENDPOINTS)


def fixture():
    times = {"fixed": 2., "vina": 4., "refined": 8.}
    source = ("fixed", "vina", "refined")
    main = []
    for i, (group, cluster) in enumerate((("g1", "k1"), ("g1", "k1"), ("g2", "k2")), 1):
        arms = {arm: s.runtime.Observation(pos, "ok", times[arm], times[arm] / 2, .2, 1.,
                                           2. if arm == "vina" else 0., 2, (1, 1, 1, 1))
                for pos, arm in enumerate(source, 1)}
        main.append(s.runtime.Case(f"cross-{i}", cluster, group, i, arms))
    old, repeated = {}, []
    for case in main[:2]:
        other = {arm: replace(observation, position=4 - observation.position,
                              wall_s=observation.wall_s * (1.5 if arm == "fixed" else 1.))
                 for arm, observation in case.observations.items()}
        repeated.append(replace(case, observations=other))
        for arm in p.ARMS:
            old[case.name, arm] = (int(arm != "refined"), 1)
    outcomes = {}
    for i, case in enumerate(main):
        fresh = dict(fixed=("ok", YES), vina=("ok", NO), refined=("ok", YES if i == 2 else NO))
        archived = dict(fixed=("ok", NO), vina=("ok", NO), refined=("ok", YES if i != 2 else NO))
        outcomes[case.name] = fresh, archived
    return s.Tables(tuple(main), tuple(repeated), outcomes, frozenset(("cross-1", "cross-3")), old)


class SupplementTest(unittest.TestCase):
    def test_prep_inclusive_ratios_and_receptor_subset(self):
        outputs = s.summarize(fixture(), draws=79, seed=11)
        req = "wall_ratio_of_sums"
        main = outputs["all_matched"]
        self.assertAlmostEqual(main["runtime"]["paired"]["fixed"]["common_success"]["timing"][req]["estimate"], 2.)
        self.assertAlmostEqual(main["preparation_inclusive_wall"]["fixed"]["common_success"][req]["estimate"], 7./3.)
        self.assertEqual(outputs["matched_no_pb115"]["runtime"]["n_cases"], 2)
        self.assertEqual(outputs, s.summarize(fixture(), draws=79, seed=11))

    def test_repeats_ratio_drift_positions_and_identical_outputs(self):
        result = s._repeat_result(fixture())
        self.assertEqual(result["n_cases"], 2)
        stats = result["arms"]["fixed"]["stats"]["both_success"]["wall"]
        self.assertEqual(stats["median_absolute_percent_change"], 50.)
        self.assertEqual(result["arms"]["fixed"]["successful_by_initial_position"]["1"]["wall"]["n_total"], 2)
        self.assertEqual(result["arms"]["fixed"]["identical_ordered_predictions"], 2)
        self.assertEqual(result["arms"]["refined"]["identical_ordered_predictions"], 0)
        drift = result["wall_ratio_repeats"]["vina_over_fixed"]["all_four_success"]
        self.assertAlmostEqual(drift["median_repeat_over_initial"], 2./3.)
        self.assertEqual(drift["paired_faster_agreements"], 2)

    def test_archival_accuracy_and_equal_group_uncertainty(self):
        table = fixture()
        record = s._accuracy(table.main, table.outcomes, draws=125, seed=6206)
        arm = record["refined_fresh_vs_archived"]["all_intended"]["endpoints"]
        for name in ("joint26_first", "joint8_first", "joint120_first"):
            row = arm[name]
            self.assertEqual((row["wins"], row["losses"]), (1, 2))
            self.assertAlmostEqual(row["case_delta_pp"], -100./3.)
            self.assertEqual(row["group_delta_pp"], 0.)
            self.assertEqual(row["group_ci95_pp"], [-100., 100.])

    def test_zero_cpu_and_invalid_physical_hierarchy(self):
        self.assertEqual(s._ratio_summary([0., 4.], [3., 12.])["median_repeat_over_initial"], 3.)
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            p.outcome_bits((1, 1, 1, 1, 0, 0, 1, 1, 1, 1), "ok")
        with self.assertRaisesRegex(ValueError, "failed prediction"):
            p.outcome_bits(YES, "timeout")


if __name__ == "__main__":
    unittest.main()
