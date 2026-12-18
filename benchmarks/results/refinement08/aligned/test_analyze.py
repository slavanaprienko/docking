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


def table(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def make():
    base, delta = [], []
    rows = [("cross-A", "g1", "c1", 0, 1, False, True),
            ("cross-B", "g1", "c1", 1, 1, True, False),
            ("cross-C", "g2", "c1", 1, 0, False, False),
            ("cross-D", "g3", "c2", 0, 1, False, True)]
    for case, group, cluster, old, new, fixture, no_pb115 in rows:
        identity = dict(case=case, panel="cross", group=group, cluster=cluster)
        base.append(dict(**identity, arm="pool_ranker", geometry=old, joint=old))
        base.append(dict(**identity, arm="published_gnina_relaxation", geometry=new, joint=old and new))
        for arm in analyze.VARIANTS:
            delta.append(dict(**identity, arm=arm, geometry=new, joint=new, status="ok" if new else "shared_preparation_failed",
                              fixture=int(fixture), no_pb115=int(no_pb115)))
    return base, delta


def read(base, delta):
    return analyze.read_tables(io.StringIO(table(base, analyze.BASE_FIELDS)),
                               io.StringIO(table(delta, analyze.DELTA_FIELDS)))


class AlignedExportTests(unittest.TestCase):
    def test_exact_delta_join_and_registered_subsets(self):
        base, delta = make()
        cases = read(base, delta)["cross"]
        self.assertEqual(len(cases), 4)
        self.assertEqual(set(analyze.select(cases, "without_fixtures")), {"cross-A", "cross-C", "cross-D"})
        self.assertEqual(set(analyze.select(cases, "novel_receptors")), {"cross-A", "cross-D"})
        self.assertEqual(cases["cross-C"].statuses["choice_shift"], "shared_preparation_failed")
        self.assertEqual(cases["cross-B"].arms["published_gnina_relaxation"], (1, 1))

    def test_join_rejects_wrong_group_missing_duplicate_and_bad_status(self):
        base, delta = make()
        for rows, pattern in (
            ([dict(delta[0], group="mismatch"), *delta[1:]], "duplicate, unmatched or inconsistent"),
            (delta[1:], "Missing a new variant"),
            ([*delta, delta[0]], "duplicate, unmatched or inconsistent"),
            ([dict(delta[0], status="failed"), *delta[1:]], "credits a failed prediction"),
            ([dict(delta[0], geometry=0), *delta[1:]], "joint no greater"),
            ([dict(delta[0], fixture=1), *delta[1:]], "disagrees on case subset"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                read(base, rows)

    def test_paired_cluster_replicates_with_unequal_group_sizes(self):
        base, delta = make()
        cases = read(base, delta)["cross"]
        draws = 287
        result = analyze.comparison(cases, "choice_shift", "pool_ranker", draws=draws)
        estimate = result["paired"]["geometry"]
        self.assertEqual((result["reference_receptor_groups"], result["dependency_clusters"]), (3, 2))
        self.assertEqual((estimate["gains"], estimate["losses"]), (2, 1))
        self.assertAlmostEqual(estimate["case_weighted"]["delta_pp"], 25.)
        self.assertAlmostEqual(estimate["reference_group_weighted"]["delta_pp"], 100. / 6.)
        indices = np.random.default_rng(6206).integers(2, size=(draws, 2))
        clusters = (((0., 3), (-.5, 2)), ((1., 1), (1., 1)))
        for w, name in enumerate(analyze.WEIGHTINGS):
            samples = []
            for draw in indices:
                values = [clusters[i][w] for i in draw]
                samples.append(100. * sum(v[0] for v in values) / sum(v[1] for v in values))
            np.testing.assert_allclose(estimate[name]["ci95_pp"], np.quantile(samples, [.025, .975]))

    def test_build_and_release_layout_lookup_and_verified_digests(self):
        base, delta = make()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            published = root / "benchmarks/results/external07/aligned.csv.gz"
            published.parent.mkdir(parents=True)
            staged = root / "build/export_aligned"
            staged.mkdir(parents=True)
            deployed = root / "benchmarks/results/refinement08/aligned"
            deployed.mkdir(parents=True)
            baseline = gzip.compress(table(base, analyze.BASE_FIELDS).encode(), mtime=0)
            update = gzip.compress(table(delta, analyze.DELTA_FIELDS).encode(), mtime=0)
            published.write_bytes(baseline)
            self.assertEqual(analyze.locate_base(directory=staged), published)
            self.assertEqual(analyze.locate_base(directory=deployed), published)
            self.assertEqual(analyze.locate_base(published, directory=deployed), published)
            delta_path = deployed / "refinement-aligned.csv.gz"
            delta_path.write_bytes(update)
            expected = analyze.comparison(read(base, delta)["cross"], "choice_shift", "pool_ranker", draws=23)
            receipt = dict(public_table_sha256=hashlib.sha256(baseline).hexdigest(),
                           delta_sha256=hashlib.sha256(update).hexdigest(), matched={"cross": 4},
                           published_and_local_base_arms=2,
                           comparisons=[dict(name="synthetic", panel="cross", result=expected)])
            receipt_path = deployed / "receipt.json"
            receipt_path.write_text(json.dumps(receipt))
            panels, read_receipt = analyze.load(published, delta_path, receipt_path)
            self.assertEqual(analyze.check(panels, read_receipt)["comparisons_checked"], 1)
            delta_path.write_bytes(update + b"changed")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                analyze.load(published, delta_path, receipt_path)


if __name__ == "__main__":
    unittest.main()
