"""Synthetic regression checks for the independent expansion protocols."""

import unittest

import numpy as np

from benchmarks.independent.expand_roster import classify
from benchmarks.independent.prepare_expansion import fit
from benchmarks.tide.expand_inventory import pair
from benchmarks.tide.prepare_expansion import transform


class ExpansionTests(unittest.TestCase):
    def test_posex_verified_nonhuman_scope_and_mutation_exclusion(self):
        protein = dict(local_taxids=["123"], sifts_taxids=["123"], uniprot=["P01234"])
        entries = {name: dict(proteins=[protein]) for name in ("1AAA", "1AAB")}
        row = dict(receptor_entry="1AAA", reference_entry="1AAB", status="excluded", missing_members=[],
                   reasons=["receptor: nonhuman or unverified local gene-source taxonomy"])
        self.assertEqual(classify(row, entries), ("nonhuman", "123", ["P01234"]))
        row["reasons"].append("receptor: explicit polypeptide mutation in deposition")
        self.assertEqual(classify(row, entries)[0], "original_nonhuman_exclusion")

    def test_tide_transform_and_posex_fit(self):
        points = np.random.default_rng(17).normal(size=(20, 3))
        shift = np.array([3., -2., 1.])
        keys = [(str(i), "ALA") for i in range(20)]
        a, b = dict(zip(keys, points)), dict(zip(keys, points + shift))
        truth, count, error, gap = transform(a, b, points[:4], points[:4] + shift)
        self.assertEqual(count, 20)
        self.assertLess(max(error, gap), 1e-10)
        np.testing.assert_allclose(truth, points[:4], atol=1e-10)
        self.assertLess(fit(b, a)[0], 1e-10)
        with self.assertRaisesRegex(ValueError, "insufficient shared CA"):
            transform(dict(list(a.items())[:7]), b, points[:4], points[:4] + shift)

    def test_tide_temporal_pair_and_diversity_cap(self):
        base = dict(accession="P01234", resolution=1.4, r_free=0.20, rscc=0.99, occupancy=1.)
        ligands = [dict(base, entry="1AAA", released="2025-01-01", ccd="ABC", graph="old", scaffold="old"),
                   dict(base, entry="1AAB", released="2026-01-01", ccd="XYZ", graph="new", scaffold="shared"),
                   dict(base, entry="1AAC", released="2026-02-01", ccd="YYY", graph="new2", scaffold="shared")]
        rows, ledger = pair(ligands, "2026-01-01", 10, 8, 1)
        self.assertEqual([row["donor"]["entry"] for row in rows], ["1AAA"])
        self.assertEqual(rows[0]["query"]["entry"], "1AAB")
        self.assertEqual([row["status"] for row in ledger], ["candidate", "scaffold_cap"])


if __name__ == "__main__":
    unittest.main()
