"""Reconcile aligned comparison rows with every archived cohort total and table."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest import TestCase, main

import numpy as np

if __package__:
    from . import aligned
else:
    import aligned


RESULTS = Path(__file__).resolve().parents[1] / "results" / "external07"
DATA = RESULTS / "aligned.csv.gz"


class ComparisonEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads((RESULTS / "aligned-receipt.json").read_bytes())
        with (RESULTS / "posex-cases.csv").open(encoding="utf-8", newline="") as stream:
            cls.metadata = {row["case"]: row for row in csv.DictReader(stream)}

    def test_roster_and_counts(self):
        source = self.receipt["sources"]
        self.assertEqual(source["binary_table_sha256"], sha256(DATA.read_bytes()).hexdigest())
        self.assertEqual(source["audit_sha256"], sha256(Path(aligned.__file__).read_bytes()).hexdigest())
        self.assertEqual(set(source["missing_published"]), {"self-8UCC_WFQ"})
        for name, n in (("self", 221), ("cross", 638)):
            with gzip.open(DATA, "rt", encoding="utf-8", newline="") as stream:
                panel = aligned.read_panel(stream, name)
            expected = {k for k, row in self.metadata.items() if row["panel"] == name}
            expected.difference_update(source["missing_published"])
            self.assertEqual(set(panel.cases), expected)
            self.assertEqual(len(expected), n)
            arms = set(source["local_plan"]["arms"]) | {"published_" + x for x in source["methods"]}
            self.assertEqual(len(arms), 55)
            self.assertEqual(set(panel.arms), arms)
            for fields, label in ((panel.clusters, "cluster"), (panel.groups, "group")):
                self.assertEqual(fields, tuple(self.metadata[k][label] for k in panel.cases))
            for cohort, flag, value in (("matched", "panel", name), ("without_fixtures", "fixture", "0"),
                                       ("novel_receptors", "no_pb115", "1")):
                keep = [self.metadata[k][flag] == value for k in panel.cases]
                actual = panel.outcomes[np.array(keep)].sum(axis=0)
                report = self.receipt["summary"][cohort][name]["arms"]
                for arm, row in zip(panel.arms, actual):
                    self.assertEqual(row.tolist(), [report[arm][k]["successes"] for k in aligned.ENDPOINTS])

    def test_printed_comparisons(self):
        document = (RESULTS / "ALIGNED.md").read_text(encoding="utf-8")
        tables = re.findall(r"^\| ([^|]+) \| (\d+ / \d+ .*)\|$", document, re.M)
        local = ("default", "thorough_fitted", "vina", "raw_native", "pool_ranker",
                 "with_history", "guided_contacts")
        published = ("alphafold3", "autodock", "boltz", "boltz1x", "chai", "deepdock",
                     "diffdock", "diffdock_l", "diffdock_pocket", "DS", "dynamicbind",
                     "equibind", "fabind", "glide", "gnina", "ifd", "interformer", "moe",
                     "neuralplexer", "protenix", "rfaa", "surfdock", "tankbind", "unimol")
        order = list(local) + ["published_" + arm for arm in published]
        self.assertEqual(len(order), len(tables))
        matched = self.receipt["summary"]["matched"]
        for arm, (title, values) in zip(order, tables):
            keys = [arm] if arm in local else [arm, arm + "_relaxation"]
            expected = [matched[p]["arms"][k][e]["successes"]
                        for k in keys for p in ("self", "cross") for e in aligned.ENDPOINTS]
            self.assertEqual([int(v) for v in re.findall(r"\d+", values)], expected, title)


if __name__ == "__main__":
    main()
