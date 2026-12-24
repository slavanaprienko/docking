"""Exercise the inference-only reader and compare each network to the training runtime."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import tiller
from .test_profiles import WEIGHTS


class TillerTests(unittest.TestCase):
    def test_index_and_readonly_weights(self):
        spec = tiller.index()
        self.assertEqual(sum(record["parameters"] for record in spec.values()), 1_536_225)
        for name in spec:
            network = tiller.load(WEIGHTS / name)
            for value in network.w.values():
                self.assertFalse(value.flags.writeable)
                self.assertEqual(value.dtype, np.float32)

    def test_unrecognized_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rigging.pt"
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "packaged checkpoint"):
                tiller.load(path)

    @unittest.skipUnless(find_spec("torch"), "reference PyTorch runtime unavailable")
    def test_training_and_inference_agree(self):
        import torch
        from benchmarks.pareto.index_weights import generate
        from . import ballast, rigging

        torch.set_num_threads(1)
        self.assertEqual(generate(), tiller.index())
        rng = np.random.default_rng(17)
        for name in tiller.index():
            path = WEIGHTS / name
            network = tiller.load(path)
            for count in (3, 9, 24):
                atom = rng.normal(size=(count, 19, 160)).astype(np.float32)
                edges = np.array([(i, i+1) for i in range(18)])
                for site in (False, True):
                    with self.subTest(checkpoint=name, count=count, site=site):
                        if name == "rigging.pt":
                            box = rng.normal(size=(count, 75)).astype(np.float32)
                            marker = rng.normal(size=(count, 15)).astype(np.float32) if site else None
                            old = rigging.scores(path, atom, edges, box, marker)
                            new = tiller.rigging_scores(path, atom, edges, box, marker)
                        else:
                            width = len(network.w["shortlist_mean" if site else "short_box_mean"])
                            features = rng.normal(size=(count, width)).astype(np.float32)
                            old = ballast.scores(path, atom, edges, features, site=site)
                            new = tiller.ballast_scores(path, atom, edges, features, site=site)
                        self.assertEqual(old[1:], new[1:])
                        np.testing.assert_allclose(old[0], new[0], rtol=1e-5, atol=1e-5)
                        self.assertEqual(old[0].argmax(), new[0].argmax())
