"""Check whole-protein resampling and strict pairing on small examples."""

from io import StringIO
from unittest import TestCase, main

import numpy as np

if __package__:
    from .compare import PairedGroups, read_panel
else:
    from compare import PairedGroups, read_panel


class TestPairedGroups(TestCase):
    def test_whole_groups(self):
        estimate = PairedGroups(["b", "a", "b", "b"], draws=251, seed=11)
        report = estimate.compare([0, 1, 1, 1], [1, 0, 1, 1])
        self.assertEqual(report["delta"], 0)
        self.assertAlmostEqual(report["macro_delta"], 1 / 3)
        self.assertEqual((report["group_win"], report["group_loss"]), (1, 1))
        draws = np.random.default_rng(11).integers(0, 2, size=(251, 2))
        expected = np.array([1, -1])[draws].sum(1) / np.array([1, 3])[draws].sum(1)
        np.testing.assert_allclose(report["delta95"], np.quantile(expected, [.025, .975]))
        np.testing.assert_allclose(estimate.counts[:, 1], draws.sum(1))

    def test_strict_inputs(self):
        with self.assertRaises(ValueError):
            PairedGroups([])
        estimate = PairedGroups(["a", "b"], draws=10)
        for values in ([True], [0, 2], [0, np.nan]):
            with self.assertRaises(ValueError):
                estimate.compare([0, 1], values)

    def test_paired_csv(self):
        header = "case,group,arm,first,top9\n"
        rows = "x,z,A,1,1\nx,z,B,0,0\n"
        groups, outcomes = read_panel(StringIO(header + rows))
        self.assertEqual(groups, ["z"])
        np.testing.assert_equal(outcomes["B"], [[0, 0]])
        for bad in ("x,z,B,1,1", "y,z,B,0,0", "x,q,C,0,0", "x,z,C,1,0", "x,z,C,,"):
            with self.assertRaises(ValueError):
                read_panel(StringIO(header + rows + bad))


if __name__ == "__main__":
    main()
