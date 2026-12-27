"""Training invariants and checks that the reported metric matches the frozen panel."""

from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import check_grad

from benchmarks.box.report import read as verify_row
from benchmarks.pareto.study import read
from benchmarks.trim.ledger import load_controls
from docking.plumbline.basis import Terms
from .compare import CONTROLS, registration
from .contrast import compare
from .fit import Batch, fit, objective, subset, target
from .forces import projected_forces
from .generate import roster
from .population import batch


class Fit(unittest.TestCase):
    def test_site_audit_requires_occupied_atoms_in_the_supplied_frame(self):
        from tempfile import TemporaryDirectory

        from rdkit import Chem

        from .clearance import site_overlap

        ligand = Chem.MolFromSmiles("CO")
        conf = Chem.Conformer(2)
        conf.SetAtomPosition(0, (0, 0, 0))
        conf.SetAtomPosition(1, (1.4, 0, 0))
        ligand.AddConformer(conf)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "reference.sdf"
            Chem.MolToMolFile(ligand, str(marker))
            receptor = root / "protein.pdb"
            row = ("panel", "case", root, marker)
            ignored = (
                "CRYST1    8.000    8.000    8.000  90.00  90.00  90.00 P 1\n"
                "ATOM      1  CA  VAL A   5       8.000   0.000   0.000  1.00  0.00           C\n"
                "ATOM      2  CB  VAL A   5       0.200   0.000   0.000  0.00  0.00           C\n"
                "ATOM      3  H   VAL A   5       0.100   0.000   0.000  1.00  0.00           H\n"
                "HETATM    4  O   HOH A 100       1.400   0.000   0.000  1.00  0.00           O\n"
            )
            receptor.write_text(ignored)
            self.assertIsNone(site_overlap(row))
            receptor.write_text(
                ignored
                + "HETATM    5  C1  FAD B  99       0.400   0.000   0.000  1.00  0.00           C\n"
                + "HETATM    6  C2  FAD B  99       0.100   0.000   0.000  1.00  0.00           C\n"
            )
            self.assertEqual(
                site_overlap(row),
                dict(panel="panel", case="case", atoms=2, matches=1,
                     residues=["HETATM FAD B 99"]),
            )

    def test_paired_resampling_holds_benchmark_weight_and_shared_cases_fixed(self):
        from types import SimpleNamespace
        from .stability import matrices, resample, evaluate, across_controls

        # A small benchmark with two groups, and another with four cases
        # but just two groups. One contrast is identical in every resample.
        panel = {i: SimpleNamespace(family=i // 4, group=i % 3) for i in range(6)}
        panel[2].group = 0

        def score(ids):
            return {k: SimpleNamespace(hit=k in ids) for k in panel}

        baseline = score({4, 5})
        models = dict(a=score({0, 1, 2, 3}), b=score({0, 4}), c=score({0, 4}))
        design = matrices(panel, baseline, models)
        sample = resample(design, 2183)
        np.testing.assert_allclose(sample[:, 0], 100.0 / 3.0)
        np.testing.assert_array_equal(sample[:, 1], sample[:, 2])
        np.testing.assert_array_equal(sample, resample(design, 2183))
        data = evaluate(panel, baseline, models, repeats=2183)
        self.assertEqual(data["a"]["omit"][0], dict(n=2, gain=-2))
        self.assertEqual(data["a"]["omit"][1], dict(n=4, gain=4))
        self.assertEqual(data["b"], data["c"])
        all_methods = across_controls(panel, {"control": baseline}, models, repeats=2183)
        self.assertEqual(all_methods["broad_comparisons"], 9)
        self.assertEqual(all_methods["pooled_comparisons"], 3)
        pooled = all_methods["results"]["all"]["control"]
        for key in models:
            self.assertEqual(pooled[key]["pooled"], data[key]["simultaneous"])
            self.assertLessEqual(pooled[key]["broad"][0], pooled[key]["pooled"][0])
            self.assertGreaterEqual(pooled[key]["broad"][1], pooled[key]["pooled"][1])
        controls = {"control": baseline, "replica": baseline}
        expanded = across_controls(panel, controls, models, repeats=2183)
        for label, records in expanded["results"].items():
            self.assertEqual(records["replica"], records["control"])
            self.assertEqual(records["control"], all_methods["results"][label]["control"])
        del models["b"][2]
        with self.assertRaises(ValueError):
            matrices(panel, baseline, models)

    def test_displacement_fit_normalizes_per_query(self):
        from .astrolabe import gram, sample
        from docking.plumbline.leeway import NAMES

        rng = np.random.default_rng(19)
        design = rng.normal(size=(8, 15, len(NAMES)))
        residual = rng.normal(size=(8, 5, 3))
        weights = rng.uniform(0.1, 1.0, len(design))
        coefficients = rng.normal(size=len(NAMES))
        data = gram(design, residual, weights)
        vector = np.r_[coefficients, -1.0]
        delta = (design @ coefficients).reshape(residual.shape) - residual
        expect = np.average(np.square(delta).sum(2).mean(1), weights=weights)
        self.assertAlmostEqual(float(vector @ data @ vector), float(expect))
        np.testing.assert_allclose(data, gram(design, residual, 5 * weights))
        with self.assertRaises(ValueError):
            gram(design, residual, -weights)
        with self.assertRaises(ValueError):
            sample({"split": "valid"}, root=None, prior=None, corpus=None)

    def test_local_force_training_keeps_stereochemistry_and_bonds(self):
        from .astrolabe import perturbations
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(Chem.MolFromSmiles("CCC[C@H](N)C(=O)O"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=17), 0)
        mol = Chem.RemoveHs(mol)
        x = mol.GetConformer().GetPositions()
        samples = perturbations(mol, x, "example")
        np.testing.assert_array_equal(samples, perturbations(mol, x, "example"))
        self.assertEqual(samples.shape, (16, len(x), 3))
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            np.testing.assert_allclose(
                np.linalg.norm(samples[:, a] - samples[:, b], axis=1),
                np.linalg.norm(x[a] - x[b]),
                atol=1e-8,
            )
        for y in samples:
            copy = Chem.Mol(mol)
            for index, point in enumerate(y):
                copy.GetConformer().SetAtomPosition(index, point)
            Chem.AssignStereochemistryFrom3D(copy, replaceExistingTags=True)
            self.assertEqual(Chem.MolToSmiles(copy), Chem.MolToSmiles(mol))

    def test_physical_equation_is_separate_from_search_context(self):
        from docking.plumbline.model import Score
        from .decompose import partitions

        weights = Path(__file__).parent / "weights"
        model = Score.load(weights / "nacre.json")
        names = tuple(model.weights)
        splits = partitions(names)
        self.assertFalse(set(splits["context"]) & set(splits["physical"]))
        self.assertEqual(set(splits["context"]) | set(splits["physical"]), set(names))
        self.assertFalse(any(n.startswith("box.") for n in splits["no_box_signal"]))
        self.assertFalse(any(n.startswith("wake.") for n in splits["no_vote_signal"]))
        with self.assertRaises(ValueError):
            partitions((*names, "site.unregistered_term"))

    def test_exported_dory_uses_only_registered_terms(self):
        import json
        from tempfile import TemporaryDirectory

        from docking.plumbline.model import Score
        from docking.plumbline.rank import parameter_count
        from .calibration import PANEL, export_dory

        values = np.arange(16.0)
        record = dict(
            weights=dict(zip(PANEL, values.tolist(), strict=True)), parameters=16
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            export_dory(out, record, 123)
            model = Score.load(out / "dory.json")
            report = json.loads((out / "dory.run.json").read_text())
            self.assertEqual(report["limit"], 123)
            self.assertNotIn("weights", report)
            self.assertEqual(parameter_count(model), 16)
            names = ("box.central",) + PANEL[::-1] + ("shape.shape",)
            x = np.arange(54.0).reshape(3, 18)
            np.testing.assert_allclose(model(Terms(names, x)), x[:, -2:0:-1] @ values)
            with self.assertRaises(ValueError):
                export_dory(out, dict(record, parameters=15), 123)

    def test_voting_fit_matches_runtime_and_finite_differences(self):
        from docking.plumbline.basins import Basins
        from docking.plumbline.rank import RULES
        from .foresail import profile, loss, landscape

        rng = np.random.default_rng(139)
        rule = RULES["mode"]
        z = profile(rule)
        n = 7
        basins = Basins(rng.normal(size=(n, 5, 3)), rng.normal(size=n), limit=128)
        scores = basins.scores[basins.ids]
        scores = scores - scores.max()
        d2 = basins.distance2
        votes, _ = landscape(z, scores[None], d2[None])
        expected = basins.free_energy(rule)[basins.ids]
        np.testing.assert_allclose(
            votes[0] - votes.min(), (expected - expected.min()) / rule.temperature
        )
        padded = np.r_[scores, -np.inf][None]
        examples = padded, np.pad(d2, ((0, 1), (0, 1)))[None], -rng.random(padded.shape)

        def fun(a):
            return loss(a, examples, 3.0, z, 0.01)

        self.assertLess(check_grad(lambda a: fun(a)[0], lambda a: fun(a)[1], z), 1e-6)

    def test_equal_weights_do_not_require_pose_labels(self):
        from .calibration import PANEL, signed_scale, subset as inputs

        spread = np.arange(1, 17, dtype=float)
        weights = signed_scale(spread, PANEL)
        np.testing.assert_allclose(abs(weights * spread), 1.0)
        self.assertLess(weights[PANEL.index("site.buried_charge")], 0)
        self.assertGreater(weights[PANEL.index("site.buried_hbond")], 0)
        batch = Batch(
            np.zeros((2, 2, 16)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            PANEL,
            [{"split": "train"}, {"split": "valid"}],
            {},
        )
        with self.assertRaises(ValueError):
            inputs(batch, 2, PANEL)
        self.assertEqual(len(inputs(batch, 1, PANEL)), 1)

    def test_vernier_counts_a_complex_once_and_keeps_padding_masked(self):
        from .regatta import Vernier, duel, pennant

        y = np.array([[1, 1.5, 2, 2.1], [1.5, 2, 3, np.inf], [2, 3, np.inf, np.inf]])
        kernel = np.repeat(np.eye(4)[None], 3, axis=0)
        score = np.array([[1.1, 1.3, 1.7, 1.9], [0.1, 0.4, 0.8, 50], [1, 2, 50, 50]])
        loss, change = Vernier.prepare(y, kernel).evaluate(score)
        value, gradient = duel(score, pennant(y, kernel))
        self.assertEqual(loss[2], value[2])
        np.testing.assert_array_equal(change[2], gradient[2])
        np.testing.assert_array_equal(change[~np.isfinite(y)], 0.0)
        np.testing.assert_allclose(change.sum(axis=1), 0.0, atol=1e-12)
        for i in range(3):
            results = []
            for cutoff in (1.0, 1.5, 2.0, 2.0):
                scale = 2.0 / cutoff if y[i].min() <= cutoff else 1.0
                targets = pennant(scale * y[i:i+1], kernel[i:i+1])
                results.append(duel(score[i:i+1], targets))
            self.assertAlmostEqual(loss[i], np.mean([r[0] for r in results]))
            np.testing.assert_allclose(change[i], np.mean([r[1][0] for r in results], axis=0))
        with self.assertRaises(ValueError):
            Vernier.prepare(y + 2, kernel)

    def test_regatta_matches_runtime_basin_vote_and_gradient(self):
        from docking.plumbline.basins import Basins
        from docking.plumbline.rank import RULES
        from .regatta import Vernier, voted, pennant
        from scipy.special import softmax

        rng = np.random.default_rng(7)
        rmsd = np.array([[0.5, 1.1, 1.7, 4.0], [1.6, 2.4, np.inf, np.inf]])
        logp, influence, mask = target(rmsd, ["A", "B"], 0.5, 1.6)
        x = rng.normal(size=(8, 4))
        prior = rng.normal(size=4)
        z = rng.normal(size=4)
        rule = RULES["mode"]
        logits = (x @ z).reshape(mask.shape)
        kernel = np.zeros((2, 4, 4))
        duplicates = np.ones(mask.shape)
        for i, row in enumerate(mask):
            m = int(row.sum())
            b = Basins(rng.normal(size=(m, 4, 3)), logits[i, row], limit=m)
            order = np.argsort(b.ids)
            d2 = b.distance2[order][:, order]
            kernel[i, :m, :m] = np.exp(-0.5 * d2 / rule.width**2)
            duplicates[i, :m] = (
                np.exp(-0.5 * d2 / rule.duplicate**2).sum(0) ** rule.attenuation
            )
            expected = softmax(b.free_energy(rule) / rule.temperature)
            mass = np.exp(logits[i, row] / rule.temperature) / duplicates[i, row]
            result = softmax(
                (1 - rule.fraction) * logits[i, row] / rule.temperature
                + rule.fraction * np.log(kernel[i, :m, :m] @ mass)
            )
            np.testing.assert_allclose(result, expected)
        for marginal, targets in (
            (0.0, None),
            (0.7, None),
            (0.95, None),
            (0.90, pennant(rmsd, kernel)),
            (0.90, Vernier.prepare(rmsd, kernel)),
        ):

            def value(v):
                return voted(
                    v,
                    x=x,
                    kernel=kernel,
                    duplicates=duplicates,
                    mask=mask,
                    influence=influence,
                    logp=logp,
                    rule=rule,
                    marginal=marginal,
                    prior=prior,
                    targets=targets,
                    ridge=0.075,
                )

            self.assertLess(
                check_grad(lambda v: value(v)[0], lambda v: value(v)[1], z), 3.0e-6
            )

    def test_flexible_force_projection_matches_solver(self):
        from rdkit import Chem
        from docking.refine import shearwater
        from docking.plumbline.leeway import NAMES

        rng = np.random.default_rng(13)
        graph = Chem.MolFromSmiles("CCCOC")
        x = rng.normal(size=(3, 5, 3))
        values = rng.normal(scale=0.001, size=(*x.shape, len(NAMES)))
        j = shearwater.frame(x, shearwater.joints(graph))
        weights = rng.normal(size=len(NAMES))
        changes = shearwater.solve(j, values @ weights, stiffness=10.0, max_turn=0.25)
        np.testing.assert_allclose(
            projected_forces(graph, x, values) @ weights,
            (j @ changes[..., None])[..., 0],
            atol=1.0e-10,
        )

    def test_gradient_with_sampled_tail_and_different_lengths(self):
        rng = np.random.default_rng(23)
        rmsd = np.array([[0.4, 2.1, 3.0, 5.0], [2.0, 2.4, np.inf, np.inf]])
        logp, influence, mask = target(rmsd, ["A", "B"], 0.5, 1.6)
        x = rng.normal(size=(8, 4))
        mass = np.array([[0.0, 0.0, 2.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
        for marginal in (0.0, 0.6, 0.95):

            def value(z):
                return objective(
                    z,
                    x=x,
                    logp=logp,
                    influence=influence,
                    mask=mask,
                    ridge=0.12,
                    marginal=marginal,
                    log_mass=mass,
                )

            self.assertLess(
                check_grad(
                    lambda z: value(z)[0], lambda z: value(z)[1], rng.normal(size=4)
                ),
                3.0e-6,
            )

    def test_tail_mass_and_fixed_seed(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(100, 2))
        rmsd = rng.random(100)
        for prior in (None, -x[:, 1]):
            ids, log_mass = subset("a", x, rmsd, 24, prior)
            self.assertEqual(len(set(ids)), 24)
            self.assertIn(rmsd.argmin(), ids)
            self.assertIn(x[:, 0].argmin(), ids)
            if prior is not None:
                self.assertIn(prior.argmax(), ids)
            self.assertAlmostEqual(np.exp(log_mass).sum(), len(x))
            np.testing.assert_array_equal(ids, subset("a", x, rmsd, 24, prior)[0])
        with self.assertRaises(ValueError):
            subset("a", x, rmsd, 7)

    def test_synthetic_fit_and_absolute_export(self):
        rng = np.random.default_rng(119)
        x = rng.normal(size=(50, 12, 3)).astype(np.float32)
        y = 1.6 - 0.4 * x[:, :, 0] + 0.4 * x[:, :, 1]
        rows = [{"family": str(i % 9), "split": "train"} for i in range(len(x))]
        names = ("site.unique_hbond", "site.buried_charge", "native.energy")
        data = Batch(x, y, np.zeros(y.shape), names, rows, {})
        model, stats = fit(
            data,
            "full",
            ridge=0.03,
            balance=0.45,
            width=1.6,
            marginal=0.55,
            use_box=True,
            steps=80,
        )
        self.assertEqual(stats["parameters"], 3)
        self.assertGreater(model.weights[names[0]], 0.0)
        self.assertLess(model.weights[names[1]], 0.0)
        self.assertLessEqual(model.weights[names[2]], 0.0)
        scores = model(Terms(names, x.reshape(-1, 3))).reshape(y.shape)
        self.assertGreater(np.mean(scores.argmax(1) == y.argmin(1)), 0.85)

    def test_validation_cannot_enter_population_fit(self):
        term = Terms(("population.energy",), np.array([[-1.0], [1.0]]))
        with self.assertRaises(ValueError):
            batch([{"split": "valid"}], [(term, np.array([0.5, 3.0]))])

    def test_roster(self):
        rows = roster()
        train = [r for r in rows if r["split"] == "train"]
        val = [r for r in rows if r["split"] == "valid"]
        self.assertEqual((len(rows), len(train), len(val)), (44628, 32663, 11965))
        self.assertFalse({r["family"] for r in train} & {r["family"] for r in val})


class Verification(unittest.TestCase):
    def test_every_affected_cofactor_profile_was_replayed_on_both_inputs(self):
        import json
        from benchmarks.box.report import outcomes
        from benchmarks.pareto.stage import sha
        from docking.plumbline.bollard import BOX_POLICY
        from .report import studies

        root = Path(__file__).parent / "evidence"
        report = json.loads((root / "clearance/report.json").read_bytes())
        scores = root / "clearance/scores.csv.gz"
        self.assertEqual(report["scores"], sha(scores))
        self.assertEqual(report["policy"], BOX_POLICY)
        self.assertRegex(report["seal"], r"^[0-9a-f]{64}$")
        affected = {(x["panel"], x["case"]) for x in report["inputs"]}
        flagged = json.loads((root / "site-overlap.json").read_bytes())["overlaps"]
        fad = {
            (x["panel"], x["case"])
            for x in flagged
            if any(name.startswith("HETATM FAD ") for name in x["residues"])
        }
        self.assertEqual(len(affected), 2)
        self.assertEqual(affected, fad)
        observed = outcomes([scores], dict.fromkeys(affected))
        wanted = {}
        for prefix in studies(root):
            protocols = json.loads(prefix.with_suffix(".json").read_bytes())[
                "protocols"
            ]
            old = [
                name
                for name, v in protocols.items()
                if v.get("wall") and v.get("box_policy") is None
            ]
            if not old:
                continue
            original = outcomes([prefix.with_suffix(".csv.gz")], registration())
            for name in old:
                wanted[name] = {k: original[name][k] for k in affected}
        self.assertEqual(observed.keys(), wanted.keys())
        for key, items in [("original_hits", wanted), ("hits", observed)]:
            counts = {
                m.removesuffix("/first"): sum(r.hit for r in v.values())
                for m, v in items.items()
            }
            self.assertEqual(report[key], counts)
            self.assertEqual(sum(counts.values()), 0)
            self.assertFalse(any(r.failed for v in items.values() for r in v.values()))

    def test_ligand_overlap_ignores_protonation_and_distinguishes_frameworks(self):
        from rdkit import Chem
        from .chartroom import category, keys

        def graph(smiles):
            return keys(Chem.MolFromSmiles(smiles))

        self.assertEqual(
            graph("CC[C@H](N)C(=O)O"),
            graph("O=C([O-])[C@H]([NH3+])CC.[Na+]"),
        )
        a = graph("c1ccccc1")
        pool = tuple({h} for h in a)
        self.assertEqual(category(graph("C1CCCCC1"), pool), "same_graph")
        self.assertEqual(category(graph("CC(O)c1ccccc1"), pool), "same_core")
        self.assertEqual(category(graph("c1cnccc1"), pool), "generic_core")
        self.assertEqual(category(graph("c1ccoc1"), pool), "new_core")
        self.assertEqual(category(graph("CCCCCC"), pool), "acyclic")
        self.assertNotEqual(graph("c1ccccc1CCc2ccccc2")[1],
                            graph("c1ccccc1Cc2ccccc2")[1])

    def test_average_per_query_is_independent_of_receptor_repetition(self):
        import gzip
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from .chartroom import summarize

        with TemporaryDirectory() as d:
            table = Path(d) / "query.csv.gz"
            cases = {("p", str(i)): None for i in range(5)}
            scores = {k: SimpleNamespace(hit=k[1] != "4") for k in cases}
            header = "panel,case,graph,training,corpus\n"
            rows = "".join(f"p,{i},{i//4},new_core,same_core\n" for i in range(5))
            table.write_bytes(gzip.compress((header + rows).encode()))
            a = summarize(table, {"trial": scores}, cases, column=0)
            group = a["different_typed_core"]
            self.assertEqual((group["n"], group["graphs"]), (5, 2))
            self.assertEqual(group["methods"]["trial"]["equal_graph_percent"], 50)
            self.assertEqual(group["methods"]["trial"]["hits"], 4)
            b = summarize(table, {"trial": scores}, cases, column=1)
            self.assertNotIn("different_typed_core", b)
            table.write_bytes(gzip.compress((header + rows.replace(
                "new_core", "same_graph", 1)).encode()))
            with self.assertRaises(ValueError):
                summarize(table, {"trial": scores}, cases, column=1)

    def test_ligand_overlap_obeys_partition_and_preserves_denominator(self):
        from collections import Counter
        from .chartroom import members, read as read_chart

        self.assertEqual(Counter(k for k, _ in members()), {"train": 8499, "valid": 3226})
        table = Path(__file__).parent / "evidence/chartroom.csv.gz"
        identities, labels = read_chart(table, registration())
        self.assertEqual((len(identities), len(labels)), (2772, 977))
        for column, matches, absent in ((0, 225, 850), (1, 283, 781)):
            groups = Counter(labels[k][column] for k in identities.values())
            self.assertEqual(groups["same_graph"], matches)
            self.assertEqual(groups["new_core"], absent)

    def test_waterline_precision_requires_the_same_valid_pose_and_every_case(self):
        import csv
        import gzip
        from tempfile import TemporaryDirectory
        from benchmarks.box.judge import COLUMNS
        from benchmarks.box.report import Case
        from .waterline import MOTION, precision

        cases = {("p", str(i)): Case("X", str(i), "apo") for i in range(4)}
        with TemporaryDirectory() as d:
            path = Path(d) / "scores.csv.gz"
            with gzip.open(path, "wt", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(COLUMNS)
                for label in ("lagoon", *MOTION, "lugwall", "meridian"):
                    method = "waterline/" + label
                    for i, distance in enumerate((1, 1.0001, 0.8)):
                        flags = "1" * 19 + ("0" if i == 2 else "1")
                        writer.writerow(
                            ["p", i, method, 1, "b" * 64, distance, flags, 1, flags[-1], ""]
                        )
                    writer.writerow(["p", 3, method, 1, "", "", "", 0, 0, "inference"])
            report = precision(path, cases, repeats=20)
            self.assertEqual(set(report["hits"].values()), {1})
            self.assertTrue(all(x["wins"] == 0 for x in report["contrasts"]))
            with self.assertRaises(ValueError):
                precision(path, {**cases, ("p", "4"): Case("X", "4", "apo")}, repeats=20)

    def test_waterline_equations_reuse_frozen_columns_and_weights(self):
        import json
        from docking.plumbline.basis import Terms
        from docking.plumbline.model import Score
        from .waterline import EVIDENCE, WEIGHTS, equations, evaluate

        archive = EVIDENCE / "equations.json"
        source = json.loads(archive.read_bytes())
        weights = equations(WEIGHTS, archive)
        for source_key, label in (("contacts", "nacre"), ("small", "dory")):
            receipt = json.loads((WEIGHTS / (label + ".run.json")).read_bytes())
            self.assertEqual(source[source_key], receipt["selection"])
        self.assertEqual(set(weights["equal16"]), set(weights["fitted16"]))
        self.assertEqual(len(weights["physical"]), 847)
        self.assertEqual(len(weights["context"]), 58)
        self.assertFalse(weights["physical"].keys() & weights["context"].keys())
        self.assertEqual(
            weights["physical"].keys() | weights["context"].keys(),
            weights["all"].keys(),
        )
        rng = np.random.default_rng(77)
        x = rng.normal(size=(7, 905)).astype(np.float32)
        names = tuple(weights["all"])
        base = Terms(names, x)
        scores = evaluate(base, weights)
        for name, label in (("all", "nacre"), ("fitted16", "dory")):
            model = Score.load(WEIGHTS / (label + ".json"))
            np.testing.assert_allclose(scores[name], model(base), atol=1e-10)
        changed = x.copy()
        changed[:, names.index("box.centroid")] += 8
        updated = evaluate(Terms(names, changed), weights)
        for name in ("physical", "contact", "no_box_signal"):
            np.testing.assert_array_equal(scores[name], updated[name])
        self.assertFalse(np.allclose(scores["all"], updated["all"]))
        with self.assertRaises(ValueError):
            evaluate(Terms(names[:-1], x[:, :-1]), weights)

    def test_receptor_effects_separate_equal_labels_in_different_benchmarks(self):
        from types import SimpleNamespace
        from .compare import group_effects

        panel = {
            i: SimpleNamespace(family="a" if i < 5 else "b", group="one")
            for i in range(6)
        }
        old = {i: SimpleNamespace(hit=i == 5) for i in panel}
        new = {i: SimpleNamespace(hit=i != 5) for i in panel}
        self.assertEqual(
            group_effects(panel, old, new, panel),
            dict(groups=2, group_mean_pp=0.0, positive_groups=1, negative_groups=1),
        )
        self.assertEqual(group_effects(panel, old, new, [5])["group_mean_pp"], -100)

    def test_validation_search_does_not_depend_on_contact_score(self):
        from .validation import read as decisions

        root = Path(__file__).parent / "evidence"
        pool = decisions("taffrail", root / "taffrail.csv.gz")["pool"]
        self.assertEqual(len(pool), 1600)
        self.assertEqual(sum(value for _, value in pool.values()), 1348)
        for name, key in (("current", "hybrid_pool"), ("nominations", "pool")):
            repeated = decisions(name, root / f"{name}.csv.gz")
            self.assertEqual(pool, repeated[key])

    def test_physical_checks_hold_at_every_resolution(self):
        from .resolution import bin_index, CUTOFFS, thresholds

        self.assertEqual(bin_index(None, False), len(CUTOFFS))
        self.assertEqual(bin_index(0.0, False), len(CUTOFFS))
        for i, t in enumerate(CUTOFFS):
            self.assertEqual(bin_index(t, True), i)
            self.assertEqual(bin_index(np.nextafter(t, np.inf), True), i + 1)
        with self.assertRaises(ValueError):
            bin_index(np.nan, True)
        values = thresholds([Path(__file__).parent / "evidence/guard.csv.gz"])
        self.assertEqual(values["GNINA default"], (70, 370, 702, 1063, 1322, 1497))
        self.assertEqual(values["safeguard/first"], (28, 311, 729, 1102, 1341, 1482))

    def test_rotor_partitions_cover_the_full_paired_panel(self):
        from collections import Counter
        from .flexibility import band, load
        from .compare import summary

        self.assertEqual(
            [band(n) for n in (0, 3, 4, 7, 8)], ["0–3", "0–3", "4–7", "4–7", "8+"]
        )
        with self.assertRaises(ValueError):
            band(-1)
        self.assertEqual(
            Counter(band(n) for n in load().values()),
            {"0–3": 941, "4–7": 1392, "8+": 439},
        )
        path = Path(__file__).parent / "evidence/guard.csv.gz"
        comparison = summary(
            [path], against="GNINA default", subset="rotors/8+", repeats=50
        )
        rows = comparison["results"]
        self.assertEqual(rows["GNINA default"]["rotors/8+"]["hit"], 119)
        self.assertEqual(rows["safeguard/first"]["rotors/8+"]["hit"], 94)

    def test_fit_receipts_reconstruct_training_only_digests(self):
        import json

        from .membership import eligible, field_selection, selection, verify

        root = Path(__file__).parent
        chosen = selection(
            root / "evidence/membership.csv.gz", mixed=False, limit=44628
        )
        self.assertEqual(len(chosen["energy"]), 31658)
        self.assertEqual(len(chosen["force"]), 30748)
        nominated = selection(
            root / "evidence/rigging-membership.csv.gz", mixed=True, limit=10000
        )
        self.assertEqual(len(nominated["margin"]), 6002)
        forces = field_selection(root / "evidence/astrolabe-membership.txt", 10000)
        self.assertEqual(len(forces["force"]), 6857)
        receipts = sorted((root / "weights").glob("*.run.json"))
        self.assertGreaterEqual(len(receipts), 20)
        for file in receipts:
            receipt = json.loads(file.read_bytes())
            choices = nominated if "criterion" in receipt else chosen
            if "field" in receipt:
                choices = forces
            with self.subTest(file=file.name):
                method, count = verify(choices, receipt)
                self.assertEqual(count, receipt["train"])
                with self.assertRaises(ValueError):
                    verify(dict(choices, **{method: choices[method][1:]}), receipt)
                with self.assertRaises(ValueError):
                    verify(choices, dict(receipt, criterion="unregistered"))
        with self.assertRaises(ValueError):
            eligible({"split": "valid"}, root=root)

    def test_lanyard_shortlists_preserve_control_pool_and_nested_hits(self):
        from .resolution import CUTOFFS, validation

        root = Path(__file__).parent / "evidence"
        for cutoff in CUTOFFS:
            trials = validation(root / "marlinspike.bins.csv.gz", "marlinspike", cutoff)
            rows = validation(root / "weir-lanyard.bins.csv.gz", "weir-lanyard", cutoff)
            self.assertEqual(rows["third/pool"], trials["third/pool"])
            for arm in ("third", "combined"):
                for model in ("standard", "weir"):
                    prefix = f"{arm}/{model}/"
                    for mode in ("top", "rose"):
                        previous = rows[prefix + "first"]
                        for rank in (3, 5, 9):
                            current = rows[prefix + mode + str(rank)]
                            self.assertTrue(
                                all(previous[k][1] <= current[k][1] for k in previous)
                            )
                            previous = current

    def test_flexible_trials_and_repeated_searches_reproduce_the_shared_controls(self):
        from .resolution import validation, validation_rows, CUTOFFS
        import csv
        import gzip
        from collections import Counter

        root = Path(__file__).parent / "evidence"
        for cutoff in CUTOFFS:
            trials, votes, repeats, prior = [
                validation(root / (name + ".bins.csv.gz"), name, cutoff)
                for name in ("marlinspike", "outrigger", "archipelago", "precision")
            ]
            self.assertEqual(trials["third/first"], votes["vote/mode"])
            self.assertEqual(trials["third/pool"], repeats["one_pool"])
            self.assertEqual(trials["base/first"], prior["leeway/2/average"])
            for k in repeats["one_pool"]:
                self.assertLessEqual(
                    repeats["one_pool"][k][1], repeats["three_pool"][k][1]
                )
                self.assertLessEqual(
                    trials["third/pool"][k][1], trials["combined/pool"][k][1]
                )
        with gzip.open(root / "archipelago.work.csv.gz", "rt") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(Counter(int(v["rounds"]) for v in rows), {1: 297, 2: 684, 3: 619})
        repeated = validation(root / "archipelago.bins.csv.gz", "archipelago", 2.0)
        for row, entry in zip(validation_rows("archipelago"), rows, strict=True):
            key = row["pair"]
            self.assertEqual(entry["pair"], key)
            method = ("original", "two", "three")[int(entry["rounds"]) - 1]
            self.assertEqual(repeated["adaptive"][key], repeated[method][key])

    def test_surface_response_preserves_reference_decisions(self):
        from .validation import read as decisions

        folder = Path(__file__).parent / "evidence"
        control = decisions("taffrail", folder / "taffrail.csv.gz")
        response = decisions("seiche", folder / "seiche.csv.gz")
        keys = control.keys() & response.keys()
        self.assertEqual(len(keys), 11)
        for key in keys:
            self.assertEqual(control[key], response[key])

    def test_motion_control_matches_all_previous_cove_decisions(self):
        from benchmarks.pareto.stage import sha
        from .resolution import validation
        from .validation import read as decisions
        import json

        root = Path(__file__).parent
        study = root / "evidence/precision.bins.csv.gz"
        prior = decisions("taffrail", root / "evidence/taffrail.csv.gz")
        new = validation(study, "precision", 2.0)
        self.assertEqual(prior["covetack_start"], new["leeway/2/average"])
        receipt = json.loads((root / "weights/astrolabe-force.run.json").read_bytes())
        self.assertEqual(receipt["prior"], sha(root / "weights/force.json"))
        self.assertEqual(receipt["energy"], sha(root / "weights/tack.json"))
        precise = validation(study, "precision", 1.0)
        for name, hits in (("leeway", 219), ("astrolabe", 275)):
            self.assertEqual(sum(v for _, v in precise[name + "/2/average"].values()), hits)

    def test_latch_preserves_controls_and_muting_cannot_change_the_shortlist(self):
        from .validation import read as decisions

        base = Path(__file__).parent / "evidence"
        prior = decisions("clasp", base / "clasp.csv.gz")
        repeat = decisions("latch", base / "latch.csv.gz")
        self.assertEqual(len(prior), 16)
        self.assertEqual(prior, {key: repeat[key] for key in prior})
        for key in ("raw", "available"):
            self.assertEqual(repeat["clasp_" + key], repeat["muted_" + key])
        for trial, n in (("clasp", 726), ("latch", 724), ("muted", 679)):
            self.assertEqual(sum(x for _, x in repeat[trial + "_start"].values()), n)

    def test_clasp_reproduces_both_controls_and_changes_only_the_terms(self):
        import json

        from .validation import read as decisions
        from docking.plumbline.clasp import NAMES
        from docking.plumbline.model import Score

        root = Path(__file__).parent
        evidence = root / "evidence"
        earlier = decisions("rigging", evidence / "rigging.csv.gz")
        repeat = decisions("clasp", evidence / "clasp.csv.gz")
        shared = earlier.keys() & repeat.keys()
        self.assertEqual(len(shared), 11)
        for name in shared:
            self.assertEqual(earlier[name], repeat[name])
        weights = root / "weights"
        a, b = [
            json.loads((weights / (k + ".run.json")).read_bytes())
            for k in ("shackle", "clasp")
        ]
        # With a zero prior for the extra terms both equations start alike.
        self.assertEqual(
            {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)},
            {"parameters", "total_parameters", "additions", "steps", "loss"},
        )
        self.assertEqual(b["additions"], [*a["additions"], "clasp"])
        base, extended = [
            Score.load(weights / (k + ".json")).weights for k in ("shackle", "clasp")
        ]
        self.assertEqual(len(base), 859)
        self.assertEqual(set(extended), set(base) | set(NAMES))
        self.assertEqual(len(extended), 907)

    def test_repeated_contact_study_reproduces_every_control_on_validation(self):
        from .validation import read as decisions

        evidence = Path(__file__).parent / "evidence"
        earlier = decisions("backstay", evidence / "backstay.csv.gz")
        repeat = decisions("rigging", evidence / "rigging.csv.gz")
        shared = earlier.keys() & repeat.keys()
        self.assertEqual(len(shared), 9)
        for name in shared:
            self.assertEqual(earlier[name], repeat[name])

    def test_after_ranking_guard_cannot_explain_a_candidate_change(self):
        from .protection import changed, check_case

        config = dict(identity=dict(weights="one", forces="two"))
        guard = dict(config, strain_guard=True)
        wall = dict(config, wall={"contact": 0.75})
        self.assertEqual(changed(config, guard), "strain")
        self.assertEqual(changed(config, wall), "cofactor")
        with self.assertRaises(ValueError):
            changed(config, dict(guard, spacing=0.5))
        with self.assertRaises(ValueError):
            changed(config, dict(wall, strain_guard=True))

        row = dict(
            status=0,
            candidates=2,
            structural_atoms=0,
            strain_adjusted_ranks=[],
            methods={"first": dict(selected=[0, 1], pose="first")},
        )
        repaired = dict(
            row,
            strain_adjusted_ranks=[1],
            methods={"first": dict(selected=[0, 1], pose="changed")},
        )
        self.assertEqual(check_case(row, repaired, "strain")["changed_first_pose"], 1)
        with self.assertRaises(ValueError):
            check_case(row, dict(repaired, strain_adjusted_ranks=[2]), "strain")
        swapped = dict(row, methods={"first": dict(selected=[1, 0], pose="second")})
        for policy in ("strain", "cofactor"):
            with self.assertRaises(ValueError):
                check_case(row, swapped, policy)
        result = check_case(row, dict(swapped, structural_atoms=1), "cofactor")
        self.assertEqual(result["changed_first_id"], 1)

    def test_short_commands_reproduce_complete_clocked_configurations(self):
        import json

        from benchmarks.pareto.stage import sha
        from docking.plumbline.bollard import Wall
        from docking.plumbline.rank import rule
        from docking.plumbline.spindrift import Drift
        from docking.plumbline.undertow import CURRENTS
        from .__main__ import MEASURED, WEIGHTS, settings
        from .audit import verify_identity

        evidence = Path(__file__).parent / "evidence"
        found = set()
        for timings in sorted(evidence.glob("*.times.csv.gz")):
            meta = timings.with_name(
                timings.name.removesuffix(".times.csv.gz") + ".json"
            )
            for key, record in json.loads(meta.read_bytes())["protocols"].items():
                name = key.removesuffix("/first")
                self.assertNotIn(name, found)
                found.add(name)
                if name == "leyden":
                    self.assertEqual(verify_identity(record, WEIGHTS), 931)
                    continue
                config = settings(name)
                for attr in (
                    "budget",
                    "sampling",
                    "seed",
                    "modes",
                    "spacing",
                    "shortlist",
                    "fraction",
                    "steps",
                    "flexible",
                    "strain_guard",
                ):
                    self.assertEqual(
                        getattr(config, attr), record.get(attr), (key, attr)
                    )
                from docking.plumbline.archipelago import protocol
                from docking.plumbline.weir import protocol as coverage_protocol

                for attr, expected in {
                    "repeats": protocol(config.repeats) if config.repeats else None,
                    "coverage": coverage_protocol(config.coverage)
                    if config.coverage
                    else None,
                    "basin": vars(rule(config.basin)) if config.basin else None,
                    "drift": vars(Drift()) if config.drift else None,
                    "wall": vars(Wall()) if config.cofactors else None,
                    "current": vars(CURRENTS[config.current])
                    if config.current
                    else None,
                }.items():
                    self.assertEqual(expected, record.get(attr), (key, attr))
                self.assertEqual(sha(config.weights), record["identity"]["weights"])
                self.assertEqual(
                    sha(config.force) if config.force else None,
                    record["identity"]["forces"],
                )
                self.assertLess(verify_identity(record, WEIGHTS), 1000)
        self.assertEqual(found, set(MEASURED))

    def test_cofactor_exclusion_policy_requires_the_matching_wall(self):
        import json
        from docking.plumbline.bollard import BOX_POLICY
        from .__main__ import WEIGHTS
        from .audit import verify_identity

        file = Path(__file__).parent / "evidence/headland.json"
        records = json.loads(file.read_bytes())["protocols"]
        lagoon = records["lagoon/first"]
        self.assertIsNone(lagoon.get("box_policy"))
        self.assertEqual(verify_identity(dict(lagoon, box_policy=BOX_POLICY), WEIGHTS), 992)
        with self.assertRaises(ValueError):
            verify_identity(dict(lagoon, box_policy="unknown"), WEIGHTS)
        with self.assertRaises(ValueError):
            verify_identity(dict(records["nacre/first"], box_policy=BOX_POLICY), WEIGHTS)

    def test_physical_failures_against_a_frozen_control(self):
        from .changes import paired

        path = Path(__file__).parent / "evidence/fairway.csv.gz"
        row = paired([path], "GNINA default", "reach/first", family="PoseBusters")
        self.assertEqual(row["n"], 308)
        self.assertEqual(row["categories"]["GNINA default"]["valid"], 199)
        self.assertEqual(row["categories"]["reach/first"]["valid"], 172)
        self.assertEqual(row["categories"]["reach/first"]["cofactor_involved"], 30)
        self.assertEqual(sum(row["transitions"].values()), 308)
        self.assertEqual(sum(row["gains"].values()) - sum(row["losses"].values()), -27)

    def test_one_pose_endpoint(self):
        from .changes import event

        base = dict(
            rmsd="2", pose="0" * 64, checks="1" * 20, near="1", hit="1", error=""
        )
        self.assertTrue(verify_row(base).hit)
        self.assertEqual(event(base), "valid")
        self.assertEqual(event(dict(base, rmsd="2.01", near="0", hit="0")), "outside")
        self.assertEqual(
            event(dict(base, checks="1" * 13 + "0" + "1" * 6, hit="0")),
            "strain_only",
        )
        self.assertEqual(
            event(dict(base, checks="1" * 14 + "00" + "1" * 4, hit="0")),
            "cofactor_involved",
        )
        self.assertFalse(verify_row(dict(base, checks="0" + "1" * 19, hit="0")).hit)
        self.assertFalse(verify_row(dict(base, rmsd="2.0001", near="0", hit="0")).hit)
        with self.assertRaises(ValueError):
            verify_row(dict(base, checks="1" * 19))
        with self.assertRaises(ValueError):
            verify_row(dict(base, rmsd="2.1"))
        self.assertFalse(
            verify_row(
                dict(base, rmsd="", pose="", error="inference", near="0", hit="0")
            ).hit
        )

    def test_control_panels(self):
        cases = registration()
        baseline = load_controls(read(CONTROLS), cases)
        self.assertEqual(len(cases), 2772)
        self.assertEqual(
            sum(
                all(m[k].seconds is not None for m in baseline.values()) for k in cases
            ),
            2766,
        )
        self.assertEqual(
            {k: sum(x.hit for x in m.values()) for k, m in baseline.items()},
            {
                "AutoDock Vina": 665,
                "QuickVina 2": 644,
                "smina": 675,
                "GNINA default": 1063,
                "GNINA fast": 976,
            },
        )

    def test_original_and_extension_results_stay_separate(self):
        from .compare import summary

        evidence = Path(__file__).parent / "evidence"
        report = summary(
            [evidence / "guard.csv.gz"], against="GNINA default", repeats=50
        )
        for method, original, added, human, extension in (
            ("safeguard/first", 791, 311, 209, 241),
            ("GNINA default", 800, 263, 200, 192),
        ):
            r = report["results"][method]
            self.assertEqual(r["original"]["n"], 2094)
            self.assertEqual(r["extension"]["n"], 678)
            self.assertEqual(r["original"]["hit"], original)
            self.assertEqual(r["extension"]["hit"], added)
            self.assertEqual(r["all"]["hit"], original + added)
            self.assertEqual(r["panel/posex"]["hit"], human)
            self.assertEqual(r["panel/posex-added"]["hit"], extension)
            self.assertEqual(r["PoseX-CD"]["hit"], human + extension)

    def test_paired_denominator_and_grouping(self):
        left = {i: ({"family": int(i >= 3)}, i == 3) for i in range(4)}
        right = {i: (info, i < 2) for i, (info, _) in left.items()}
        record = compare(left, right, repeats=100)
        self.assertEqual(record["pp"], 25.0)
        self.assertLess(record["mean_group_pp"], 0.0)
        with self.assertRaises(ValueError):
            compare(left, {k: v for k, v in right.items() if k < 3})


if __name__ == "__main__":
    unittest.main()
