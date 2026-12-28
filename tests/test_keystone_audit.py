"""Protect the release chain and denominators without private coordinates."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from research.keystone import audit
from research.keystone.external import stats
from research.tributary.kit import load


class Custodian(unittest.TestCase):
    def test_validation_totals_and_artifact(self):
        frozen = audit.verify_runtime(audit.HERE)
        verified = audit.validation(audit.HERE, frozen)
        self.assertEqual(verified["role"], "validation")

    def test_reversed_order_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "event times"):
            audit.timeline("2026-12-28T22:40:00+00:00", "2026-12-28T21:35:00+00:00")

    def test_paired_counts_change_when_only_one_column_changes(self):
        new = load(audit.HERE / "validation.json")
        old = load(audit.OLD / "validation.json")
        new["groups"]["cross"][0][4] += 1
        with self.assertRaisesRegex(ValueError, "paired validation counts"):
            audit.recount(new["groups"]["cross"], old["groups"]["cross"], "cross", new)

    def test_omissions_stay_in_denominator(self):
        ok = SimpleNamespace(valid=True, rmsd=0.8, near=True, failure=None)
        missed = SimpleNamespace(valid=False, rmsd=4.0, near=False, failure=None)
        invalid = SimpleNamespace(valid=False, rmsd=1.5, near=True, failure=None)
        failure = SimpleNamespace(valid=False, rmsd=None, near=False, failure="docking")
        groups = dict(a="one", b="two", c="two", d="two")
        data = {m: dict(a=missed, b=ok, c=invalid, d=failure) for m in stats.METHODS}
        data["truss"] = dict(a=ok, b=missed, c=ok, d=failure)
        result = stats.inspect(stats.tabulate(data, groups), draws=500)
        self.assertEqual(result["cases"], 4)
        self.assertEqual(result["rate"][:2], [0.5, 0.25])
        self.assertEqual(result["macro"][:2], [0.666667, 0.166667])
        self.assertEqual(result["delta_macro"][1], 0.5)
        self.assertEqual(result["geometry"][:2], [2, 2])
        self.assertEqual(result["failures"][:2], [1, 1])
        self.assertEqual((result["gained"][1], result["lost"][1]), (2, 1))
        del data["truss"]["d"]
        with self.assertRaisesRegex(ValueError, "Different panels"):
            stats.tabulate(data, groups)

    def test_previous_judge_bootstrap(self):
        panel = load(audit.OLD / "external.json")["panels"]["posex"]
        duplicate = [[n, [row[0], *row]] for n, row in panel["counts"]]
        new = stats.inspect(duplicate)
        stats.compare_control(new, panel)
        for k in ("delta", "delta_interval", "delta_macro", "delta_macro_interval"):
            self.assertEqual(new[k][1:], panel[k])
        changed = deepcopy(new)
        changed["counts"][0][1][-1][0] += 1
        with self.assertRaisesRegex(ValueError, "Control group"):
            stats.compare_control(changed, panel)
        corrupt = deepcopy(duplicate)
        corrupt[0][1][0][-1] = corrupt[0][0] + 1
        with self.assertRaisesRegex(ValueError, "Impossible"):
            stats.inspect(corrupt)
