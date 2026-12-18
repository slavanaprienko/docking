import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from . import analyze
except ImportError:
    import analyze


def row(case, group, cluster, arm, hit, *, status="ok", fixture=False, no_pb115=True,
        frozen_common=True, history="with_prior_below_0p40"):
    return dict(case=case, panel="cross", group=group, cluster=cluster, arm=arm, status=status,
                common_status="ok", fixture=int(fixture), no_pb115=int(no_pb115),
                frozen_common_vina=int(frozen_common), history_stratum=history,
                **{name: int(hit) for name in analyze.OUTCOMES})


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, analyze.FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


class RefinementAnalysisTests(unittest.TestCase):
    def test_whole_cluster_intervals_and_equal_group_weight(self):
        setup = [
            ("cross-A", "g1", "c1", (1, 0)),
            ("cross-B", "g1", "c1", (1, 1)),
            ("cross-C", "g2", "c1", (0, 1)),
            ("cross-D", "g3", "c2", (1, 0)),
        ]
        rows = [row(case, group, cluster, arm, hit) for case, group, cluster, votes in setup
                for arm, hit in zip(("choice_shift", "pool_ranker"), votes)]
        cases = analyze.read_table(io.StringIO(table(rows)))["cross"]
        draw_count = 257
        result = analyze.compare(cases, "choice_shift", "pool_ranker", draws=draw_count, seed=6206)
        contrast = result["endpoints"]["joint26_first"]
        self.assertEqual(result["cases"], 4)
        self.assertEqual(result["reference_receptor_groups"], 3)
        self.assertEqual(result["dependency_clusters"], 2)
        self.assertEqual((contrast["candidate_successes"], contrast["reference_successes"]), (3, 2))
        self.assertEqual((contrast["gains"], contrast["losses"]), (2, 1))
        self.assertAlmostEqual(contrast["case_weighted"]["delta_pp"], 25.)
        self.assertAlmostEqual(contrast["reference_group_weighted"]["delta_pp"], 100. / 6.)

        indices = np.random.default_rng(6206).integers(2, size=(draw_count, 2))
        clusters = (((0., 3), (-.5, 2)), ((1., 1), (1., 1)))
        for weighting, label in enumerate(analyze.WEIGHTINGS):
            expected = []
            for draw in indices:
                values = [clusters[i][weighting] for i in draw]
                expected.append(100. * sum(value[0] for value in values) / sum(value[1] for value in values))
            np.testing.assert_allclose(contrast[label]["ci95_pp"], np.quantile(expected, [.025, .975]))

    def test_original_comparator_cohort_and_subsets(self):
        rows = []
        for case, group, cluster, fixture, previous_match in (
                ("cross-A", "g1", "c1", False, False), ("cross-B", "g2", "c2", True, True)):
            rows.extend(row(case, group, cluster, arm, arm == "choice_shift",
                            frozen_common=not previous_match and not fixture,
                            fixture=fixture, no_pb115=not previous_match,
                            status="run_timeout" if arm == "default" and fixture else "ok",
                            history="history_unknown" if fixture else "with_prior_below_0p40")
                        for arm in analyze.ARMS)
        cases = analyze.read_table(io.StringIO(table(rows)))["cross"]
        for scope in ("frozen_primary_common_vina", "without_disclosed_fixtures", "no_pb115_receptor_overlap",
                      "history_unknown", "with_qualifying_history"):
            result = analyze.compare(cases, "choice_shift", "vina", subset=scope, draws=25)
            self.assertEqual(result["cases"], 1)
            self.assertIsNone(result["endpoints"]["joint120_top9"]["case_weighted"]["ci95_pp"])
        variant_common = analyze.compare(cases, "choice_shift", "vina", sampling="common_success", draws=25)
        self.assertEqual(variant_common["cases"], 2)

    def test_reject_failures_hierarchy_duplicates_and_wrong_grouping(self):
        q = row("cross-A", "g1", "c1", "choice_shift", 1)
        baseline = row("cross-A", "g1", "c1", "pool_ranker", 0)
        for arms, text in (
            ([dict(q, status="run_timeout"), baseline], "credits a failed prediction"),
            ([dict(q, geom_top9=0), baseline], "first-pose outcome"),
            ([dict(q, joint120_first=0), baseline], "joint endpoint hierarchy"),
            ([q, baseline, q], "repeated arm"),
            ([q, dict(baseline, cluster="c2")], "conflicting case metadata"),
            ([q, baseline, dict(q, case="cross-B")], "incomplete arm roster"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                analyze.read_table(io.StringIO(table(arms)))

    def test_receipt_checker_and_tamper_detection(self):
        rows = [row("cross-A", "g1", "c1", arm, arm == "choice_shift") for arm in analyze.ARMS]
        csv_text = table(rows)
        cases = analyze.read_table(io.StringIO(csv_text))["cross"]
        comparison = analyze.compare(cases, "choice_shift", "pool_ranker", draws=25)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            files = Path(directory)
            archive = files / "refinement.csv.gz"
            receipt = files / "receipt.json"
            payload = gzip.compress(csv_text.encode(), mtime=0)
            archive.write_bytes(payload)
            receipt.write_text(json.dumps(dict(table_sha256=hashlib.sha256(payload).hexdigest(),
                                               panel_sizes={"cross": 1}, frozen_common_vina_sizes={"cross": 1},
                                               comparisons=[dict(panel="cross", result=comparison, name="synthetic")])))
            self.assertEqual(analyze.check(archive, receipt)["checked_comparisons"], 1)
            archive.write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ValueError, "digest differs"):
                analyze.check(archive, receipt)


if __name__ == "__main__":
    unittest.main()
