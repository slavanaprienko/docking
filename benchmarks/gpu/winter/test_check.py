import csv
import unittest
from .check import HERE, clusters, validate


class RosterTests(unittest.TestCase):
    def setUp(self):
        with (HERE / "roster.csv").open() as f:
            self.rows = list(csv.DictReader(f))

    def test_identity(self):
        self.assertEqual(len(validate(self.rows)), 178)
        q = [r for r in self.rows if r["status"] == "query"]
        self.assertEqual(len(q), 87)
        cross = [r for r in q if r["donor"]]
        self.assertEqual(len(cross), 70)
        self.assertEqual(len(set(clusters(cross))), 16)
        self.assertEqual(sum(r["unseen_gpu"] == "1" for r in cross), 21)

    def test_same_structure(self):
        r = next(r for r in self.rows if r["donor"])
        r["donor"] = r["case"]
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_transitive(self):
        group = clusters(
            [
                dict(accession=a, graph=g)
                for a, g in [("A", "x"), ("B", "y"), ("B", "x"), ("C", "y"), ("D", "z")]
            ]
        )
        self.assertEqual(group, ["A", "A", "A", "A", "D"])
