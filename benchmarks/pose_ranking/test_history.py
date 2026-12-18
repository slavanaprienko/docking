from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from benchmarks.pose_ranking.history import (HistoryTemplate, graph_key, guide_mappings, plan_history,
                                             rank_history, rank_prepared)


def _named(smiles):
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetProp("ccd_name", f"A{atom.GetIdx() + 1}")
    return mol


def _ring():
    angle = np.arange(6) * (np.pi / 3)
    return np.column_stack((1.4 * np.cos(angle), 1.4 * np.sin(angle), np.zeros(6)))


def _fixture():
    query = _named("Cc1ccccc1")
    earlier = _named("CCc1ccccc1")
    places = np.vstack(([2.75, 0., 0.], _ring())).astype(np.float32)
    earlier_xyz = np.vstack(([4.1, 0., 0.], [2.75, 0., 0.], _ring()))
    n = 36
    poses = np.repeat(places[None, :, :], n, axis=0)
    poses[:, :, 0] += np.arange(n, dtype=np.float32)[:, None] * 1.2
    archive = {
        "poses_A": poses,
        "native_energy": np.linspace(-10., -5., n, dtype=np.float32),
        "preference": np.zeros(n, dtype=np.float32),
        "evidence": np.zeros(n, dtype=np.float32),
        "ranked_indices": np.arange(35, 11, -1, dtype=np.uint32),
        "ccd_names": np.array([a.GetProp("ccd_name") for a in query.GetAtoms()]),
    }
    mapping = tuple((i + 1, i) for i in range(7))
    template = HistoryTemplate("earlier", earlier, earlier_xyz, 0.2, mappings=(mapping,))
    return query, archive, template


class HistoryTests(unittest.TestCase):
    def test_search_and_reranking_use_the_same_mapped_templates(self):
        query, archive, template = _fixture()
        excluded = replace(template, source_id="query")
        plan = plan_history(query, [excluded, template], query_source_id="query")
        (budget, targets), = guide_mappings(plan)
        self.assertEqual(budget, 96)
        self.assertEqual([name for name, _ in targets], list(archive["ccd_names"]))
        np.testing.assert_array_equal([xyz for _, xyz in targets], template.coordinates[1:])
        scores = np.arange(len(archive["poses_A"]), dtype=np.float32)
        ranking = rank_prepared(plan, archive, contact_overlap=scores)
        ordinary = rank_history(query, archive, [template], query_source_id="query")
        np.testing.assert_array_equal(ranking.with_history, ordinary.with_history)
        self.assertEqual(len(set(ranking.with_contacts)), 24)
        with self.assertRaisesRegex(ValueError, "Contact overlap"):
            rank_prepared(plan, archive, contact_overlap=scores[:1])
        with self.assertRaisesRegex(ValueError, "finite"):
            rank_prepared(plan, archive, contact_overlap=np.full(len(scores), np.nan))
        absent = plan_history(query, [excluded], query_source_id="query")
        self.assertEqual(guide_mappings(absent), [])
        self.assertIsNone(rank_prepared(absent, archive).with_contacts)

    def test_graph_key_ignores_protonation_tautomer_and_stereo(self):
        self.assertEqual(graph_key(Chem.MolFromSmiles("c1ccncc1")),
                         graph_key(Chem.MolFromSmiles("c1cc[nH+]cc1")))
        self.assertEqual(graph_key(Chem.MolFromSmiles("F[C@H](Cl)Br")),
                         graph_key(Chem.MolFromSmiles("F[C@@H](Cl)Br")))
        self.assertEqual(graph_key(Chem.MolFromSmiles("CC(=O)C")),
                         graph_key(Chem.MolFromSmiles("C=C(O)C")))
        self.assertNotEqual(graph_key(Chem.MolFromSmiles("CCCO")),
                            graph_key(Chem.MolFromSmiles("CC(O)C")))

    def test_frozen_mapping_ranks_aligned_candidate_and_reports_replay_inputs(self):
        query, archive, template = _fixture()
        result = rank_history(query, archive, [template], query_source_id="query")
        self.assertEqual(result.scores.shape, (36, 12))
        self.assertEqual(result.scores.dtype, np.dtype("float32"))
        for order in (result.aligned_only, result.with_history):
            self.assertEqual(order[0], 0)
            self.assertEqual(len(order), len(set(order)))
            self.assertEqual(len(order), 24)
        record, = result.templates
        self.assertEqual(record.status, "ok")
        self.assertEqual(record.mappings, template.mappings)
        self.assertEqual(record.coverage, 1.)
        self.assertEqual(record.fraction, 7 / 8)
        self.assertEqual(record.weight, 1.)
        self.assertEqual(record.confidence, result.confidence)

    def test_identical_graph_and_query_source_are_skipped(self):
        query, archive, template = _fixture()
        qxyz = archive["poses_A"][0]
        duplicate = HistoryTemplate("other", Chem.MolFromSmiles("[CH3+]c1ccccc1"), qxyz, 0.)
        conflict = replace(template, source_id=" QuErY ")
        result = rank_history(query, archive, [duplicate, conflict], query_source_id="query")
        self.assertEqual([r.status for r in result.rejected], ["identical_query_graph", "query_source"])
        self.assertEqual(result.confidence, 0.)
        np.testing.assert_array_equal(result.with_history, archive["ranked_indices"])
        np.testing.assert_array_equal(result.aligned_only, archive["ranked_indices"])
        np.testing.assert_array_equal(result.scores, np.zeros((36, 12)))

    def test_template_priority_deduplicates_and_frozen_order_can_be_retained(self):
        query, archive, template = _fixture()
        more_preferred = replace(template, source_id="high", priority=0.7)
        prior = replace(template, source_id="low", priority=0.2)
        ordered = rank_history(query, archive, [prior, more_preferred], query_source_id="query")
        self.assertEqual(ordered.templates[0].source_id, "high")
        self.assertEqual(ordered.rejected[0].status, "duplicate_template_graph")
        frozen = rank_history(query, archive, [prior, more_preferred], query_source_id="query",
                              preserve_template_order=True)
        self.assertEqual(frozen.templates[0].source_id, "low")

    def test_timeout_uses_shape_and_chemistry_without_a_map(self):
        query, archive, template = _fixture()
        with patch("benchmarks.pose_ranking.history.rdFMCS.FindMCS", return_value=SimpleNamespace(canceled=True)):
            timeout = rank_history(query, archive, [replace(template, mappings=None)], query_source_id="query")
        frozen = rank_history(query, archive, [replace(template, mappings=(), mapping_status="timeout")],
                              query_source_id="query")
        self.assertEqual(timeout.templates[0].status, "timeout")
        self.assertEqual(timeout.templates[0].mapped_atoms, 0)
        self.assertGreater(timeout.confidence, 0)
        np.testing.assert_array_equal(timeout.with_history, frozen.with_history)
        np.testing.assert_array_equal(timeout.scores, frozen.scores)

    def test_automatic_mcs_and_explicit_query_names(self):
        query, archive, template = _fixture()
        names = tuple(archive["ccd_names"])
        for atom in query.GetAtoms():
            atom.ClearProp("ccd_name")
        result = rank_history(query, archive, [replace(template, mappings=None)], query_source_id="query",
                              query_atom_names=names)
        self.assertEqual(result.templates[0].status, "ok")
        self.assertEqual(result.templates[0].mapped_atoms, 7)

    def test_invalid_names_geometry_mapping_and_archives(self):
        query, archive, template = _fixture()
        with self.assertRaisesRegex(ValueError, "query atom order"):
            rank_history(query, archive | {"ccd_names": archive["ccd_names"][::-1]}, [template],
                         query_source_id="query")
        with self.assertRaisesRegex(ValueError, "implausible bond length"):
            rank_history(query, archive, [replace(template, coordinates=np.zeros((8, 3)))],
                         query_source_id="query")
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            rank_history(query, archive, [replace(template, mappings=(((1, 0),) * 6,))],
                         query_source_id="query")
        with self.assertRaisesRegex(ValueError, "connected common scaffold"):
            broken = ((0, 3), (1, 4), (2, 2), (3, 0), (4, 6), (5, 1))
            rank_history(query, archive, [replace(template, mappings=(broken,))],
                         query_source_id="query")
        with self.assertRaisesRegex(ValueError, "finite numeric array"):
            rank_history(query, archive | {"evidence": np.full(36, np.nan)}, [template],
                         query_source_id="query")
        with self.assertRaisesRegex(ValueError, "unique in-range"):
            rank_history(query, archive | {"ranked_indices": np.zeros(24, dtype=np.uint32)}, [template],
                         query_source_id="query")

    def test_empty_archive_retains_empty_rank_orders(self):
        query, archive, template = _fixture()
        archive = {key: value if key == "ccd_names" else value[:0] for key, value in archive.items()}
        result = rank_history(query, archive, [template], query_source_id="query")
        self.assertEqual(result.with_history.size, 0)
        self.assertEqual(result.aligned_only.size, 0)
        self.assertEqual(result.scores.shape, (0, 12))
        self.assertEqual(result.templates[0].source_id, "earlier")


if __name__ == "__main__":
    unittest.main()
