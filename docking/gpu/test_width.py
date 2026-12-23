"""Check compatibility of original and widened Contest checkpoints."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from .contest import Contest
from .ranking import Ranker


class CheckpointTests(unittest.TestCase):
    def test_wide(self):
        torch.manual_seed(17)
        net = Contest(512).eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 4357122)
        with tempfile.TemporaryDirectory() as folder:

            def write(seed, width):
                torch.save(
                    dict(seed=seed, width=width, epochs=12, state=net.state_dict()),
                    Path(folder) / f"contest-{seed}.pt",
                )

            for seed in (41, 113, 997):
                write(seed, 512)
            ranker = Ranker(folder)
            row = dict(
                scalar=np.zeros((4, 3, 222), np.int8),
                lig=np.zeros((3, 69)),
                adj=np.eye(3),
                pos=np.ones((4, 3, 3)),
            )
            out = ranker.scores(row, prior=0)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_allclose(out, np.full(4, out[0]), atol=1e-5)
            write(113, 64)
            with self.assertRaisesRegex(ValueError, "width"):
                Ranker(folder)
