#!/usr/bin/env python3
"""Rerank a screened shortlist with the evaluated target-specific 2D ensemble."""

import argparse
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from activity_ranking import DIM, fit_predict, get_label, morgan_generator, sparse_fp
from dock_shortlist import load_candidates
from rerank_fingerprints import bulk_fingerprints, dense_fingerprints, path_fingerprints
from rerank_graphs import count_matrix, open_graphs, parse
from source_index import add_source_argument


def labeled_molecules(path, resolve=parse):
    entries = json.loads(path.read_text())['compounds']
    known = {}
    for entry in entries:
        key, molecule = resolve(entry['smiles'], f"Invalid training SMILES for {entry['id']}")
        label = get_label(entry)
        if key in known and known[key][1] != label:
            raise ValueError(f"Conflicting activity labels for {entry['id']}")
        known[key] = molecule, label, entry['smiles']
    if len({label for _, label, _ in known.values()}) != 2:
        raise ValueError('The ensemble requires measured actives and inactives')
    return known


def rerank(known_path, source, shortlist, keep, *, source_index=None, workers=4, path_cache=None,
           feature_cache=None):
    start = perf_counter()
    ranked, smiles, source_hash = load_candidates(shortlist, source, source_index=source_index)
    return rerank_rows(known_path, ranked, smiles, source_hash, keep, workers=workers,
                       path_cache=path_cache, feature_cache=feature_cache, start=start)


def rerank_rows(known_path, ranked, smiles, source_hash, keep, *, workers=4, path_cache=None,
                feature_cache=None, start=None):
    """Rerank candidate rows whose source SMILES have already been verified."""
    if start is None:
        start = perf_counter()
    if path_cache is not None and feature_cache is not None:
        raise ValueError('Specify one fingerprint cache')
    generator = morgan_generator()
    with open_graphs(feature_cache, generator, DIM) as graphs:
        return _rank(known_path, ranked, smiles, source_hash, keep, generator, workers,
                     feature_cache if graphs is not None else path_cache, graphs, start)


def _rank(known_path, ranked, smiles, source_hash, keep, generator, workers, path_cache, graphs, start):
    resolve = graphs.resolve if graphs is not None else parse
    known = labeled_molecules(known_path, resolve)
    training, labels, measured_smiles = zip(*known.values())
    candidates = []
    seen = set(known)
    for row in ranked:
        key, molecule = resolve(smiles[row['id']], f"Invalid candidate SMILES for {row['id']}")
        if key not in seen:
            candidates.append((row, molecule))
            seen.add(key)
    if not candidates:
        raise ValueError('No novel candidate structures in shortlist')
    mols = [*training, *(molecule for _, molecule in candidates)]
    texts = [*measured_smiles, *(smiles[row['id']] for row, _ in candidates)] if path_cache else None
    train = np.arange(len(training))
    test = np.arange(len(training), len(mols))
    labels = np.asarray(labels, dtype=np.int8)
    timings = {}
    percentiles = []

    def score(name, data, before):
        features_wall = perf_counter() - before
        raw, model_timing, _ = fit_predict(name, data, train, test, labels)
        timings[name] = dict(features=features_wall, **model_timing)
        percentiles.append(rankdata(raw, method='average') / len(test))

    with threadpool_limits(limits=1):
        before = perf_counter()
        if graphs is None:
            counts = sparse_fp(mols, generator, True)
            packed = graph_stats = None
        else:
            records, graph_stats = graphs.fingerprints(texts, workers)
            counts = count_matrix(records, DIM)
            packed = [record[2] for record in records]
        score('morgan', counts, before)
        del counts
        before = perf_counter()
        path_generator = rdFingerprintGenerator.GetRDKitFPGenerator(
            minPath=1, maxPath=5, fpSize=DIM, numBitsPerFeature=2)
        materialize = graphs.molecule if graphs is not None else None
        paths, cache_stats = path_fingerprints(path_generator, mols, texts, DIM, workers, path_cache,
                                              materialize=materialize)
        score('path', paths, before)
        del paths
        before = perf_counter()
        bits = (bulk_fingerprints(generator, mols, workers) if packed is None else
                list(map(DataStructs.CreateFromBinaryText, packed)))
        score('nearest', bits, before)
        before = perf_counter()
        tree_bits = map(DataStructs.BitVectToBinaryText, bits) if packed is None else packed
        score('trees', dense_fingerprints(tree_bits, DIM), before)
    scores = np.mean(percentiles, axis=0)
    order = np.argsort(-scores, kind='stable')[:keep]
    top = []
    for index in order:
        row = candidates[index][0]
        top.append(dict(row, first_stage_score=row.get('score'), score=float(scores[index])))
    result = dict(ranker='target_2d_ensemble', cache_source_sha256=source_hash,
                  input_candidates=len(ranked), scored=len(candidates),
                  known_or_duplicate=len(ranked) - len(candidates), training_compounds=len(training),
                  returned=len(top), times=timings, wall_seconds=perf_counter() - start)
    if cache_stats is not None:
        result['path_cache'] = cache_stats
    if graph_stats is not None:
        result['graph_cache'] = graph_stats
    result['top'] = top
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--known', required=True, type=Path)
    add_source_argument(parser)
    parser.add_argument('--shortlist', required=True, type=Path)
    parser.add_argument('--keep', required=True, type=int)
    parser.add_argument('--workers', type=int, default=4, help='parallel fingerprint workers (default 4)')
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument('--path-cache', type=Path, help='reusable SQLite cache of path fingerprints')
    cache.add_argument('--feature-cache', type=Path, help='SQLite cache of canonical identities and fingerprints')
    args = parser.parse_args()
    if args.keep <= 0:
        parser.error('--keep requires a positive integer')
    if args.workers <= 0:
        parser.error('--workers requires a positive integer')
    try:
        result = rerank(args.known, args.source, args.shortlist, args.keep, source_index=args.source_index,
                        workers=args.workers, path_cache=args.path_cache, feature_cache=args.feature_cache)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
