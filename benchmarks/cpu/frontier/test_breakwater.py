"""Small correctness checks for Breakwater's rigid perturbations and losses."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from benchmarks.cpu.frontier import train_breakwater as breakwater
from docking.refine.tessera import WIDTH, pair_features


class BreakwaterTests(unittest.TestCase):
    def test_rigid_symmetric_perturbations(self):
        reference = np.array([[0., 0., 0.], [3., 0., 0.], [0., 4., 0.], [0., 0., 5.]]) + 125.
        xyz, rmsd = breakwater.perturbations(reference, "external-example")
        repeated, _ = breakwater.perturbations(reference, "external-example")
        np.testing.assert_array_equal(xyz, repeated)
        np.testing.assert_array_equal(xyz[0], reference)
        self.assertEqual(len(xyz), 37)
        np.testing.assert_allclose(rmsd[1::2], rmsd[2::2], atol=2.e-5)
        for distance in breakwater.RADII:
            self.assertEqual(np.isclose(rmsd, distance, atol=2.e-5).sum(), 12)
        distances = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=-1)
        np.testing.assert_allclose(distances, np.broadcast_to(distances[0], distances.shape), atol=3.e-5)

    def test_local_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(37)
        matrix = sparse.csr_matrix(rng.normal(size=(8, 5)))
        batch = (matrix, rng.normal(size=8), np.array([0., .5, .5, 1., 1., 0., 2., 2.]),
                 np.array([5, 3]), np.array([25, 36]), np.array(["A", "B"]))
        coefficients = rng.normal(size=5) * .2
        weights = {"A": 1., "B": .6}
        gradient, _ = breakwater.local_gradient(batch, coefficients, weights, .5)
        numerical = []
        for i in range(len(coefficients)):
            delta = np.zeros_like(coefficients)
            delta[i] = 1.e-5
            lo = breakwater.local_gradient(batch, coefficients - delta, weights, .5)[1]
            hi = breakwater.local_gradient(batch, coefficients + delta, weights, .5)[1]
            numerical.append((hi - lo) / 2.e-5)
        np.testing.assert_allclose(gradient, numerical, rtol=1.e-5, atol=1.e-6)

    def test_native_energy_protocol_preserves_sparse_basis(self):
        poses = np.zeros((2, 1, 3))
        ordinary = f"WIDTH {WIDTH} 1\n2 3:0.25 7:1.5\n1 5:2.5\n"
        native = f"WIDTH {WIDTH} 1 NATIVE1\n-1.5 2 3:0.25 7:1.5\n4.5 1 5:2.5\n"
        with patch("docking.refine.tessera.subprocess.run") as run:
            run.return_value.stdout = ordinary
            baseline = pair_features("binary", "receptor", "ligand", poses)
            self.assertEqual(run.call_args.args[0], ["binary", "receptor", "ligand"])
            run.return_value.stdout = native
            matrix, energy = pair_features("binary", "receptor", "ligand", poses, native_energy=True)
            self.assertEqual(run.call_args.args[0][-1], "--native-energy")
        self.assertEqual((baseline != matrix).nnz, 0)
        np.testing.assert_array_equal(energy, [-1.5, 4.5])

    def test_audit_and_local_validation(self):
        families = [f"F{i}" for i in range(100)]
        train = next(f for f in families if not breakwater.validation_family(f))
        valid = next(f for f in families if breakwater.validation_family(f))
        rows = [
            dict(pair=key, family=family, validation=is_valid, matrix=sparse.csr_matrix((3, WIDTH)),
                 energy=np.array([0., 1., 2.]), rmsd=np.array([0., .5, .5]), heavy=25)
            for key, family, is_valid in (("1ABC_A", train, False), ("2DEF_B", valid, True))
        ]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            block = directory / "block-0000.npz"
            breakwater.tessera.save_shard(block, rows)
            roster = [dict(key=row["pair"], family=row["family"], validation=row["validation"]) for row in rows]
            (directory / "manifest.json").write_text(json.dumps(dict(width=WIDTH, cases=roster)))
            keys = [row["pair"] for row in rows]
            block.with_suffix(".json").write_text(json.dumps(dict(requested=keys, accepted=keys, failures=[])))
            paths, weights, receipt = breakwater.audit(directory, set(), local=True)
            self.assertEqual(weights, {train: 1})
            self.assertEqual(receipt["validation_cases"], 1)
            self.assertEqual(receipt["training_accessions"], [train])
            quality = breakwater.validate_local(paths, np.zeros(WIDTH))
            self.assertEqual(quality[1.]["crystal_first"], 1)
            self.assertEqual(quality[1.]["discrimination"], 1.)
            self.assertEqual(quality[1.]["near_pair_discrimination"], 1.)
            with self.assertRaisesRegex(ValueError, "Excluded benchmark endpoint"):
                breakwater.audit(directory, {"2DEF"}, local=True)

            decoy_dir = directory / "decoy"
            decoy_dir.mkdir()
            decoys = []
            for row in rows:
                decoys.append(dict(row, pair=row["pair"] + "__3GHI_C",
                                   matrix=sparse.csr_matrix(([1., 2.], ([0, 2], [10, 10])),
                                                            shape=(3, WIDTH)),
                                   rmsd=np.array([.8, 3., 4.])))
            breakwater.tessera.save_shard(decoy_dir / "block-0000.npz", decoys)
            (decoy_dir / "manifest.json").write_text(json.dumps(dict(width=WIDTH, pairs=[r["pair"] for r in decoys])))
            initial = directory / "tessera.txt"
            breakwater.save_model(initial, np.zeros(WIDTH))
            output = directory / "breakwater.txt"
            args = SimpleNamespace(tessera_data=decoy_dir, data=directory, initial_field=initial,
                                   initial_strength=1., output=output, epochs=1, learning_rate=.004,
                                   local_weight=1., symmetry_weight=.5)
            with patch.object(breakwater, "exclusions", return_value=(set(), {})):
                breakwater.train(args)
            self.assertEqual(output.read_text().splitlines()[0], "FDPAIR1")
            receipt = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(len(receipt["history"]), 2)
            self.assertEqual(receipt["model_sha256"], breakwater.sha256(output))


if __name__ == "__main__":
    unittest.main()
