"""Tests for input accounting and the separate answer-informed diagnostic."""
import csv
from importlib.util import module_from_spec, spec_from_file_location
import io
from pathlib import Path
import unittest

import numpy as np


def load(name):
    spec = spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load("comparison")
crop = load("crop_summary")


class Inputs(unittest.TestCase):
    header = "case,sequence_smiles,smiles,accession_match\n"

    def test_groups_reordered(self):
        observation = compare.groups(io.StringIO(self.header + "a,1,1,1\nb,2,1,0\n"), ["b", "a"])
        np.testing.assert_equal(observation, [[2, 1, 0], [1, 1, 1]])

    def test_fail_closed(self):
        for lines in ("a,1,1,0\n", "a,1,1,0\na,1,1,0\nb,2,2,0\n",
                      "a,1,1,0\nb,1,2,0\n", "a,1,1,0\nb,2,2,2\n", "a,1,1,0\nb,0,2,0\n"):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                compare.groups(io.StringIO(self.header + lines), ["a", "b"])

    def test_same_smiles_different_sequences(self):
        text = "PDB_CCD_ID,PROTEIN_SEQUENCE,LIGAND_SMILES\na,AB,CC\nb,AC,CC\nc,AB,CC\n"
        labels = compare.source_groups(io.StringIO(text), ["cross-b", "cross-a", "cross-c"])
        np.testing.assert_equal(labels, [[1, 1], [2, 1], [2, 1]])
        self.assertAlmostEqual(compare.mean_per_group(np.array([0, 1, 1]), labels[:, 0]), .5)
        with self.assertRaises(ValueError):
            compare.source_groups(io.StringIO(text + "a,AB,CC\n"), ["cross-a"])
        with self.assertRaises(ValueError):
            compare.source_groups(io.StringIO(text), ["cross-x"])

    def test_archive(self):
        summary = compare.run()
        self.assertEqual(summary["distinct_sequence_smiles"], 228)
        self.assertEqual(summary["af3_mixed_outcome_inputs"], 0)
        self.assertEqual(summary["methods"][compare.AF3]["hits"], 440)
        self.assertEqual(summary["methods"][compare.SURF]["hits"], 487)


class Diagnostic(unittest.TestCase):
    def parse(self, *spec):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=crop.HEADER)
        writer.writeheader()
        for row in spec:
            writer.writerow({**dict.fromkeys(crop.ARMS, 0), "case": "a", **row})
        stream.seek(0)
        return crop.read_outcomes(stream, ["a"])

    def test_rotations_are_averaged_per_case(self):
        data = self.parse(dict(slate="raw", rotated=6, any=1), dict(slate="choices", any=1))
        self.assertAlmostEqual(data["raw"]["rotated"][0], .5)

    def test_invalid_or_incomplete_outcomes(self):
        row = dict(slate="choices", any=1)
        for rows in ((row,), (row, row), (row, dict(slate="raw")), (row, dict(slate="raw", any=1, rotated=13)),
                     (dict(slate="choices", residues=1), dict(slate="raw", any=1))):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.parse(*rows)

    def test_binary_intervals_match_reference(self):
        groups = crop.PairedGroups(["a", "a", "b", "c"], draws=500)
        a, b = np.array([1, 1, 0, 1]), np.array([0, 0, 1, 1])
        result = crop.contrast(a, b, groups)
        self.assertAlmostEqual(result["delta"], .25)
        self.assertAlmostEqual(result["macro_delta"], 0)
        for name, value in result.items():
            np.testing.assert_allclose(value, groups.compare(a, b)[name])

    def test_archive(self):
        summary = crop.run()
        self.assertEqual((summary["n"], summary["clusters"]), (638, 42))
        self.assertEqual(summary["raw"]["any"]["hits"], 526)


if __name__ == "__main__":
    unittest.main()
