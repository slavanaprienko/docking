"""Checks for the training-only expansion of pose lists."""

import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from benchmarks.gpu.train_extra import augment, resample
from benchmarks.gpu.pack_extra import CHANNELS, bucket


class SamplingTest(unittest.TestCase):
    def test_shared_anchor(self):
        meta = np.array([[0, 1, 2], [1, 0, 3]])
        base = {k: np.zeros((2, 24) if k == "rms" else (2, 24, 3)) for k in CHANNELS}
        row = {k: np.zeros((3,) if k == "rms" else (3, 2)) for k in CHANNELS}
        row["err"][1:] = 1
        packed = bucket(meta, base, [row, None])
        np.testing.assert_array_equal(packed["counts"], [2, 0])
        np.testing.assert_array_equal(packed["err"][0], [[1, 1, 0], [1, 1, 0]])
        self.assertFalse(packed["err"][1].any())
        with self.assertRaises(ValueError):
            bucket(meta, base, [row, row])
        row["rms"][0] = 1
        with self.assertRaises(ValueError):
            bucket(meta, base, [row, None])

    def test_training_only(self):
        d = {k: torch.arange(24).expand(2, -1) for k in CHANNELS}
        batch = [(d, np.array([[0], [1]]), None)]
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "b001.npz"
            extra = {k: np.tile(np.arange(24, 48), (2, 1)) for k in CHANNELS}
            np.savez(f, counts=[18, 1], **extra)
            with self.assertRaises(ValueError):
                augment(batch, Path(td))
            np.savez(f, counts=[18, 0], **extra)
            augment(batch, Path(td))
        resample(batch, 41, 0)
        first = d["rms"].clone()
        self.assertEqual(len(first[0].unique()), 24)
        self.assertTrue(24 <= first[0].max() < 42)
        for k in CHANNELS:
            torch.testing.assert_close(d[k], first)
            torch.testing.assert_close(d[k][1], torch.arange(24))
        resample(batch, 41, 1)
        for k in CHANNELS:
            torch.testing.assert_close(d[k], torch.arange(24).expand(2, -1))
        resample(batch, 41, 0)
        torch.testing.assert_close(first, d["rms"])


class SingleHitTest(unittest.TestCase):
    def test_hit_miss_and_padding(self):
        from benchmarks.gpu.train_extra import single_hit

        rms = torch.full((4, 50), 2.0)
        rms[0, :5] = 1.0
        rms[1, :30] = 1.0
        rms[2, 35:] = 0.0
        rms[3, 30] = 0.0
        counts = torch.tensor([44, 46, 35, 42])
        u = torch.rand(rms.shape)
        for ranked in (True, False):
            idx = single_hit(rms, counts, u, ranked=ranked)
            self.assertTrue((idx < counts[:, None]).all())
            self.assertTrue(all(len(row.unique()) == 24 for row in idx))
            good = (rms.gather(1, idx) < 2).sum(1)
            self.assertEqual(good[[0, 2, 3]].tolist(), [1, 0, 1])
            self.assertGreaterEqual(good[1].item(), 8)
            if ranked:
                self.assertEqual((idx[0] < 24).sum().item(), 20)
                self.assertEqual((idx[3] < 24).sum().item(), 23)
