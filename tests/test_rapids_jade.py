"""Synthetic tests for the small CPU score and its deployable inference path."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rdkit import Chem

from test_tributary import sample
from docking.tributary import chemistry, eddy
from docking.rapids import cairn, ford

try:
    from docking.tributary import observables
    from docking.rapids import sounding, jade
    from docking.rapids.__main__ import main
    from research.rapids.ford import resolve, NAMES
except ImportError:
    # Only skip when the native module is missing.
    import importlib.util

    if importlib.util.find_spec("docking.tributary._rill") is not None:
        raise
    observables = None


@unittest.skipIf(observables is None, "Build Rill first")
class Jade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdb, cls.query, cls.box = sample()
        cls.s = chemistry.prepare(cls.pdb, cls.query, cls.box)
        cls.native = cls.s.native()
        cls.settings = [
            dict(breadth=11, rounds=2, limit=7, seed=i, spacing=0.5) for i in (14, 81)
        ]
        cls.pools = [cls.native.search(**spec) for spec in cls.settings]
        cls.xyz = np.concatenate([a["xyz"] for a in cls.pools])
        cls.x = np.concatenate(
            [observables.measure(cls.native, a)[0] for a in cls.pools]
        )
        cls.rng = np.random.default_rng(432)
        cls.score = cls.rng.normal(0, 0.02, 373)
        cls.weights = cls.rng.normal(0, 0.01, 306)

    def artifact(self, policy):
        model = dict(
            format="jade/1",
            policy=policy,
            hydrogens=False,
            provenance=dict(role="train", cases=4469, scope="complete"),
            search=list(self.settings),
            score=dict(zip(sounding.names(), self.score, strict=True)),
            force=dict(zip(eddy.names(), self.weights, strict=True)),
        )
        return dict(candidate=jade.fingerprint(model), **model)

    def test_column_meanings_and_pool(self):
        self.assertEqual(len(set(sounding.names())), 373)
        ref = observables.names()
        nonpair, pairs, mapping = cairn.core()
        for i, name in enumerate(sounding.names()[:265]):
            self.assertEqual(name, ref[nonpair[i]])
        # Compare every physical pair's projection to an independent accumulation.
        refpool = np.zeros((len(self.x), 108), dtype=np.float64)
        for q, column in enumerate(pairs):
            a, b = divmod(q // 3, 11)
            k = 6 * cairn.LIG_PAIR[a] + cairn.PRO_GROUP[b]
            self.assertEqual(int(mapping[q // 3, k]), 1)
            self.assertEqual(ref[column].split(".")[-1], sounding.BANDS[q % 3])
            refpool[:, 3 * k + q % 3] += self.x[:, column]
        np.testing.assert_allclose(
            cairn.reduce_pairs(self.x)[:, 265:], refpool, rtol=1e-5, atol=1e-6
        )

    def test_energy_basin_equivariance(self):
        x = cairn.reduce_pairs(self.x)
        d = np.sqrt(ford.pair_distances(self.xyz, self.s.symmetry)).astype("f")
        for method in ("contacts", "dispersion", "depth", "potential", "shrink"):
            y = sounding.basin(x, d, 1.65, method)
            self.assertLess(y.shape[1] + 306, 1000)
            self.assertTrue(np.isfinite(y).all())
            rev = sounding.basin(x[::-1], d[::-1, ::-1], 1.65, method)
            np.testing.assert_allclose(
                y, rev[::-1], atol=3e-5 if method != "dispersion" else 2e-2, rtol=1e-4
            )
        with self.assertRaises(ValueError):
            sounding.basin(x, d[0], 1.65, "shrink")

    def test_training_and_live_path_agree(self):
        modes = ford.Modes.select(
            self.s, self.xyz, cairn.reduce_pairs(self.x) @ self.score
        )
        expected, _ = resolve(self.s, modes, self.weights)
        for policy in ("strong", "local"):
            xyz, detail = jade.decide(
                self.s, self.xyz, self.x, self.score, self.weights, policy
            )
            np.testing.assert_array_equal(xyz, expected[NAMES.index(policy)])
            self.assertAlmostEqual(
                detail["linear_score"], sum(detail["linear_terms"].values())
            )
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.json"
                path.write_text(json.dumps(self.artifact(policy)))
                fit = jade.Engine(path)
                out = fit.predict(self.pdb, self.query, self.box)
                data = Chem.ForwardSDMolSupplier(io.BytesIO(out.sdf.encode()))
                new = next(data)
                self.assertEqual(new.GetProp("rank"), "1")
                self.assertEqual(new.GetProp("engine"), "jade")
                np.testing.assert_allclose(
                    new.GetConformer().GetPositions(), xyz, atol=5.1e-5
                )
                self.assertEqual(
                    out.sdf, fit.predict(self.pdb, self.query, self.box).sdf
                )

    def test_non_training_unavailable_and_altered_recipe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            for mode in ("corrupt", "held", "score", "search"):
                record = self.artifact("strong")
                del record["candidate"]
                if mode == "held":
                    record["provenance"]["role"] = "validation"
                if mode == "score":
                    record["score"].pop("pose.energy")
                if mode == "search":
                    record["search"] *= 2
                record["candidate"] = (
                    "corrupted" if mode == "corrupt" else jade.fingerprint(record)
                )
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    jade.Engine(path)

    def test_cli_outputs_and_no_overwrite(self):
        import contextlib

        with TemporaryDirectory() as root:
            root = Path(root)
            files = [
                root / n
                for n in (
                    "p.pdb",
                    "q.sdf",
                    "box.json",
                    "pose.sdf",
                    "result.json",
                    "model.json",
                )
            ]
            for p, source in zip(
                files[:3], (self.pdb, self.query, self.box), strict=True
            ):
                p.write_bytes(source)
            files[-1].write_text(json.dumps(self.artifact("local")))
            cmd = [
                *map(str, files[:4]),
                "--explain",
                str(files[4]),
                "--model",
                str(files[-1]),
            ]
            self.assertEqual(main(cmd), 0)
            self.assertEqual(json.loads(files[4].read_text())["attempts"], 88)
            original = files[3].read_bytes()
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                main(cmd)
            self.assertEqual(files[3].read_bytes(), original)
