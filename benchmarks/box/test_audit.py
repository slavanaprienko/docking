"""Small counterexamples for test-set exclusion and accession grouping."""

import unittest

from .audit import cohort, verify, verify_pairs
from .plan import split


class TrainingRoster(unittest.TestCase):
    def setUp(self):
        self.first = dict(pair="1ABC_LIG__2ABC_MED", family="P12345", split=split("P12345"), redock=False)

    def test_check_both_ends(self):
        self.assertEqual(verify_pairs([self.first], set()), {"1ABC", "2ABC"})
        for blocked in ("1ABC", "2ABC"):
            with self.subTest(blocked=blocked), self.assertRaises(ValueError):
                verify_pairs([self.first], {blocked})
        with self.assertRaises(ValueError):
            verify_pairs([self.first] * 2, set())

    def test_partitions_and_eligibility(self):
        other = "valid" if self.first["split"] == "train" else "train"
        leaked = dict(self.first, pair="3ABC_LIG__4ABC_MED", split=other)
        with self.assertRaises(ValueError):
            verify_pairs([self.first, leaked], set())
        with self.assertRaises(ValueError):
            cohort([self.first, leaked], dict(registered=2, omitted=[], train=1, valid=1))
        with self.assertRaises(ValueError):
            cohort([self.first], dict(registered=1, omitted=["unregistered"], train=0, valid=0))

    def test_shipped_models(self):
        self.assertEqual(set(verify()), {"sounder", "gannet", "helm"})
