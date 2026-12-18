#!/usr/bin/env python3
"""Propose a batch for a human-target assay using supplied experimental outcomes.

Start with an empty compounds list for a diverse first batch. Use similarity
when only actives are known, then fit a classifier once both classes are
measured. Docking scores are never used as activity labels.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import heapq
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

from assay_labels import get_label
from fingerprint_screen import (FEATURES, _TanimotoRanker, _TopK, _binary_block, _cache_metadata, _eligible_rows,
                                _morgan_generator as morgan_generator, _ranking, _read_shard, _reference_matrix,
                                integer)
from source_index import add_source_argument, find_smiles

DIVERSITY_SEED = 42
STREAM_CACHE_BYTES = 96 * 1024 * 1024


def LogisticRegression(**options):
    """Load the classifier only after both assay classes have been measured."""
    from sklearn.linear_model import LogisticRegression as classifier
    return classifier(**options)


def assay_classifier():
    return LogisticRegression(C=1.0, solver='liblinear', class_weight='balanced', max_iter=500, random_state=0)


def canonical_structure(molecule):
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def scaffold(molecule):
    core = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    return core or 'acyclic:' + Chem.MolToSmiles(molecule, isomericSmiles=False)


def parse_molecule(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return molecule, canonical_structure(molecule) if molecule is not None else None


def measured_fingerprints(structures):
    """Build the strict reference matrix once in measurement order."""
    from scipy.sparse import csr_matrix

    generator = morgan_generator()
    columns, offsets = [], [0]
    for molecule, _ in structures.values():
        columns.extend(np.flatnonzero(generator.GetFingerprintAsNumPy(molecule)).tolist())
        offsets.append(len(columns))
    return csr_matrix((np.ones(len(columns), dtype=np.float64), columns, offsets),
                      shape=(len(structures), FEATURES))


def fit_measurements(known, *, parse=parse_molecule, retain=None):
    raw = known if isinstance(known, bytes) else known.read_bytes()
    rows = json.loads(raw)['compounds']
    if not isinstance(rows, list):
        raise ValueError('Expected a list of measured compounds')
    identifiers, structures = {}, {}
    for row in rows:
        identity = row['id']
        if type(identity) not in (str, int) or str(identity).split() != [str(identity)]:
            raise ValueError('Each measured compound needs a single nonempty ID')
        identity = str(identity).encode()
        molecule, canonical = parse(row['smiles'])
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError(f'Invalid measured SMILES for ID {row["id"]}')
        if 'active' not in row:
            raise ValueError(f'Missing measured active label for ID {row["id"]}')
        label = get_label(row)
        if identifiers.setdefault(identity, canonical) != canonical:
            raise ValueError(f'Conflicting measured structures for ID {row["id"]}')
        _, previous = structures.setdefault(canonical, (molecule, label))
        if previous != label:
            raise ValueError(f'Conflicting measured labels for ID {row["id"]}')
    positives = sorted(key for key, (_, active) in structures.items() if active)
    negatives = sorted((key for key, (_, active) in structures.items() if not active),
                       key=lambda key: (sha256(key.encode()).digest(), key))
    if retain is not None:
        retain['structures'] = structures
        retain['fingerprints'] = measured_fingerprints(structures) if structures else None
    model = None
    info = dict(measurements_sha256=sha256(raw).hexdigest(), measured_ids=len(identifiers),
                measured_unique_structures=len(structures), measured_actives=len(positives),
                measured_inactives=len(negatives), training_actives=0, training_inactives=0)
    if positives and negatives:
        from activity_ranking import sparse_fp
        from threadpoolctl import threadpool_limits

        training = positives + negatives[:max(20, 4 * len(positives))]
        molecules, labels = zip(*(structures[key] for key in training), strict=True)
        if retain is None:
            features = sparse_fp(molecules, morgan_generator(), counts=False)
        else:
            positions = {key: i for i, key in enumerate(structures)}
            features = retain['fingerprints'][[positions[key] for key in training]]
        with threadpool_limits(limits=1):
            model = assay_classifier().fit(features, labels)
        if retain is not None:
            retain['training'] = features, labels
        info.update(training_actives=len(positives), training_inactives=len(training) - len(positives))
    return model, identifiers, set(structures), {scaffold(structures[key][0]) for key in positives}, info


def binary_shard(cache, metadata, shard):
    data = _read_shard(cache, metadata, shard, fields='binary')
    ids = data['ids']
    return ids, _binary_block(data, len(ids))


class ActiveScores:
    """Reuse certified Tanimoto maxima for unchanged binary fingerprint blocks."""

    def __init__(self, budget=8 << 20):
        self.budget = budget
        self.keys = frozenset()
        self.blocks = {}

    def start(self, references, rank):
        if (not self.budget or not 64 <= references.shape[0] <= 4096
                or references.indices.nbytes > (2 << 20)):
            return None
        # The query set may grow in any order. Removing a fingerprint
        # invalidates its maxima, even when the number of references is fixed.
        ptr = references.indptr
        keys = [references.indices[a:b].tobytes() for a, b in zip(ptr[:-1], ptr[1:], strict=True)]
        current = frozenset(keys)
        previous = self.blocks if self.keys <= current else {}
        extra = [i for i, key in enumerate(keys) if key not in self.keys]
        delta = _TanimotoRanker(references[extra]) if previous and extra else None
        self.keys, self.blocks = current, {}
        remaining = self.budget

        def score(shard, block, top, visited):
            nonlocal remaining
            size = block.shape[0] * 8 + 256
            allowed = rank.shortlist_cutoff(top, visited)
            if size > remaining:
                return rank.at_cutoff(block, allowed)
            remaining -= size
            # Include row boundaries, even with unchanged IDs. All data are
            # binary ones and every block has the same fixed feature width.
            digest = sha256(block.indptr)
            digest.update(block.indices)
            identity = (block.shape[0], digest.digest())
            saved = previous.pop(shard, None)
            # A pruned score is a lower bound, exact at its recorded floor
            # or higher. Require k eligible rows meeting that floor before
            # using it. A wider pool can force a fresh comparison.
            valid = saved is not None and saved[0] == identity
            if valid and saved[1] > allowed:
                valid = top.rows >= top.keep and top.cutoff() >= saved[1] / 256
            if valid and delta is None:
                _, cutoff, values = saved
            else:
                work = delta if valid else rank
                # Save exact scores for smaller sets. For larger sets keep
                # native prefix pruning with the conservative sketch floor.
                cutoff = 112 if work.references.shape[0] >= 512 and allowed >= 112 else 0
                values = work.at_cutoff(block, cutoff)
                if valid:
                    values = np.maximum(saved[2], values)
                    cutoff = max(saved[1], cutoff)
            self.blocks[shard] = (identity, cutoff, values)
            return values

        return score


class StreamShards:
    """Reuse decoded binary shards within a bounded memory budget."""

    def __init__(self, budget=STREAM_CACHE_BYTES):
        self.budget = budget
        self.used = 0
        self.blocks = {}
        self.active_scores = ActiveScores(min(8 << 20, budget // 8))

    @staticmethod
    def version(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def read(self, cache, metadata, shard):
        ids, block, _ = self._read(cache, metadata, shard, ranked=False)
        return ids, block

    def read_ranked(self, cache, metadata, shard):
        return self._read(cache, metadata, shard, ranked=True)

    def _read(self, cache, metadata, shard, *, ranked):
        suffix = 'seg' if 'format' in metadata else 'npz'
        path = cache / f'{shard:06d}.{suffix}'
        current = self.version(path)
        saved = self.blocks.get(path)
        if saved is not None:
            before, source, used, ids, block, order = saved
            if before != current or source != metadata['source_sha256']:
                del self.blocks[path]
                self.used -= used
                saved = None
        if saved is None:
            ids, block = binary_shard(cache, metadata, shard)
            used = ids.nbytes + block.data.nbytes + block.indices.nbytes + block.indptr.nbytes
            if self.used + used > self.budget or self.version(path) != current:
                return ids, block, None
            order = None
            self.blocks[path] = (current, metadata['source_sha256'], used, ids, block, order)
            self.used += used
        if ranked and order is None and self.used + len(ids) * np.dtype(np.intp).itemsize <= self.budget:
            order = np.argsort(ids)
            self.blocks[path] = (current, metadata['source_sha256'], used + order.nbytes, ids, block, order)
            self.used += order.nbytes
        return ids, block, order


def indexed_eligibility(ids, order, queries):
    left = ids.searchsorted(queries, side='left', sorter=order)
    right = ids.searchsorted(queries, side='right', sorter=order)
    matches = left < right
    if not matches.any():
        return None
    eligible = np.ones(len(ids), dtype=bool)
    for a, b in zip(left[matches], right[matches], strict=True):
        eligible[order[a:b]] = False
    return eligible


def score_pool(cache, metadata, coefficient, intercept, measured_ids, limit, *, references=None,
               read=binary_shard, read_ranked=None, shard_ends=None, active_scores=None):
    visited = excluded = 0
    top = _TopK(limit)
    rank = _TanimotoRanker(references) if references is not None else None
    reuse = active_scores.start(references, rank) if rank is not None and active_scores is not None else None
    excluded_ids = measured_ids.keys() if isinstance(measured_ids, dict) else set(measured_ids)
    # Fixed-width ndarray IDs omit their trailing padding in the original
    # bytes membership check. Preserve full query lengths for exact exclusion.
    queries = (np.asarray([i for i in excluded_ids if not i.endswith(b'\0')], dtype='S')
               if (rank is None or reuse is not None) and excluded_ids and read_ranked is not None else None)
    for shard in range(metadata['shards']):
        order = None
        if queries is not None:
            ids, block, order = read_ranked(cache, metadata, shard)
        else:
            ids, block = read(cache, metadata, shard)
        ordinal = np.arange(visited, visited + len(ids))
        first = visited
        visited += len(ids)
        if shard_ends is not None:
            shard_ends.append(visited)
        eligible = (indexed_eligibility(ids, order, queries)
                    if order is not None and queries.size <= len(ids) // 2 else _eligible_rows(ids, excluded_ids))
        if rank is None:
            scores = block @ coefficient + intercept
        elif reuse is not None:
            scores = reuse(shard, block, top, first)
        if eligible is not None:
            excluded += len(ids) - int(eligible.sum())
            if not eligible.any():
                continue
            ids, ordinal = ids[eligible], ordinal[eligible]
            if rank is None or reuse is not None:
                scores = scores[eligible]
            else:
                block = block[eligible]
        if rank is not None and reuse is None:
            scores = rank.shortlist_scores(block, top, first)
        top.add(ids, scores, ordinal)
    if visited != metadata['rows']:
        raise ValueError('Fingerprint cache row count disagrees with manifest')
    return top.finish(), visited, excluded


def diversity_pool(cache, metadata, measured_ids, limit, *, shard_ends=None):
    """Hash-sample unmeasured IDs before parsing candidate structures."""
    visited = excluded = 0
    prefix = f'{DIVERSITY_SEED}|'.encode()

    def candidates():
        nonlocal visited, excluded
        for shard in range(metadata['shards']):
            ids = _read_shard(cache, metadata, shard, fields='ids')['ids']
            for ordinal, identity in enumerate(ids.tolist(), visited):
                if identity in measured_ids:
                    excluded += 1
                else:
                    yield sha256(prefix + identity).digest(), identity, ordinal
            visited += len(ids)
            if shard_ends is not None:
                shard_ends.append(visited)

    pool = heapq.nsmallest(limit, candidates())
    if visited != metadata['rows']:
        raise ValueError('Fingerprint cache row count disagrees with manifest')
    return ([row[1] for row in pool], [None] * len(pool), [row[2] for row in pool]), visited, excluded


def cold_fingerprint(smiles):
    return morgan_generator().GetFingerprint(Chem.MolFromSmiles(smiles.decode()))


def diverse_picks(eligible, negatives, target, snapshot=None, *, indexed_bits=None):
    """Start MaxMin with any measured inactive structures already picked."""
    if not target:
        return []
    generator = morgan_generator()
    bits = [generator.GetFingerprint(Chem.MolFromSmiles(text)) for text in sorted(negatives)]
    first = list(range(len(bits)))
    if indexed_bits is not None:
        bits.extend(indexed_bits)
    elif snapshot is None:
        bits.extend(generator.GetFingerprint(row[3]) for row in eligible)
    else:
        bits.extend(snapshot.fingerprints(eligible))
    order = MaxMinPicker().LazyBitVectorPick(bits, len(bits), len(first) + target,
                                            firstPicks=first, seed=DIVERSITY_SEED)
    selected = [eligible[i - len(first)] for i in list(order)[len(first):]]
    if indexed_bits is not None:
        return [(*row[:3], row[3], 'maxmin') for row in selected]
    return [(*row[:3], scaffold(row[3] if snapshot is None else snapshot.molecule(row)), 'maxmin') for row in selected]


def locate_structures(source, reference_hash, ranked_ids, measured_ids, *, source_index=None, parse=parse_molecule):
    ranked = set(ranked_ids)
    found = find_smiles(source, reference_hash, ranked | measured_ids.keys(), source_index=source_index)
    if ranked - found.keys():
        raise ValueError('A scored candidate ID is missing from the source library')
    for identity in measured_ids.keys() & found.keys():
        _, canonical = parse(found[identity].decode())
        if canonical != measured_ids[identity]:
            raise ValueError(f'Measured structure for {identity.decode()} disagrees with the source library')
    return found


def unique_pool(top, structures, measured_structures, *, parse=parse_molecule, indexed=None):
    eligible, seen, skipped_measured, skipped_duplicates = [], set(), 0, 0
    for identity, score, ordinal in zip(*top, strict=True):
        if indexed is None:
            value, canonical = parse(structures[identity].decode())
            if value is None:
                raise ValueError(f'Cached candidate {identity.decode()} has unusable SMILES in the source library')
        else:
            canonical, value = indexed[identity]
        if canonical in measured_structures:
            skipped_measured += 1
        elif canonical in seen:
            skipped_duplicates += 1
        else:
            seen.add(canonical)
            eligible.append((identity, score, ordinal, value))
    return eligible, skipped_measured, skipped_duplicates


def acquire(eligible, active_scaffolds, target, *, indexed=False):
    def core_for(value):
        return value if indexed else scaffold(value)

    score_count = math.ceil(.8 * target)
    leaders = [(*row[:3], core_for(row[3]), 'score') for row in eligible[:score_count]]
    represented = active_scaffolds | {row[3] for row in leaders}
    novel, fallback = [], []
    for row in eligible[score_count:]:
        if len(leaders) + len(novel) == target:
            break
        core = core_for(row[3])
        if core in represented:
            fallback.append((*row[:3], core, 'score_fill'))
        else:
            novel.append((*row[:3], core, 'novel_scaffold'))
            represented.add(core)
    return leaders + novel + fallback[:target - len(leaders) - len(novel)], len(novel)


def cold_profiles(source_index, metadata, smiles):
    """Use optional chemistry only if it matches the authoritative cold source bytes."""
    from assay_chemistry_index import lookup

    try:
        return lookup(source_index, metadata, set(smiles), {}, parse_molecule, expected_smiles=smiles)
    except ValueError:
        # Cold acquisition historically reads just the source rows, even on a
        # plain snapshot or when unrelated precomputed chemistry is unusable.
        return None


class StrictNovelty:
    def __init__(self, structures, active_scaffolds, fingerprints=None):
        from assay_bit_pairs import scaffold_group

        self.groups = {scaffold_group(scaffold(mol)) for mol, _ in structures.values()}
        self.active_groups = len({scaffold_group(core) for core in active_scaffolds})
        if fingerprints is None and structures:
            fingerprints = measured_fingerprints(structures)
        self.fingerprints = fingerprints

    def eligible(self, rows, wanted, *, indexed, snapshot, load_shard, shard_ends, cached_cores=None):
        from assay_bit_pairs import novel_fingerprints, scaffold_group, selected_fingerprints

        if not self.groups or not rows:
            return rows[:wanted], None, 0, 0
        if cached_cores is not None:
            cores = (cached_cores[row[0]][1] for row in rows)
        else:
            cores = (row[3] if indexed else scaffold(snapshot.molecule(row) if snapshot is not None else row[3])
                     for row in rows)
        candidates = [row for row, core in zip(rows, cores, strict=True) if scaffold_group(core) not in self.groups]
        same_scaffold = len(rows) - len(candidates)
        if not candidates:
            return [], None, same_scaffold, 0
        fingerprints = selected_fingerprints(candidates, shard_ends, load_shard)
        allowed = novel_fingerprints(fingerprints, self.fingerprints)
        near = len(candidates) - len(allowed)
        positions = allowed[:wanted]
        return [candidates[i] for i in positions], fingerprints[positions], same_scaffold, near


def next_batch(source, cache, known, keep, pool_limit, *, source_index=None, cold_cache=None,
               stream_shards=None, parse=parse_molecule, strict_novelty=False, bit_pairs=False,
               cold_bits=cold_fingerprint):
    start = perf_counter()
    if keep < 1 or pool_limit < keep:
        raise ValueError('Require 1 <= keep <= pool-limit')
    metadata = _cache_metadata(cache)
    strict = strict_novelty or bit_pairs
    retained = {} if strict else None
    model, ids, chemistry, active_scaffolds, training = fit_measurements(known, parse=parse, retain=retained)
    novelty = StrictNovelty(retained['structures'], active_scaffolds, retained['fingerprints']) if strict else None
    read = binary_shard if stream_shards is None else stream_shards.read
    read_ranked = None if stream_shards is None else stream_shards.read_ranked
    coefficient = intercept = references = active_scores = None
    if model is not None:
        coefficient, intercept = model.coef_[0], float(model.intercept_[0])
        if coefficient.shape != (FEATURES,) or not np.isfinite(coefficient).all() or not math.isfinite(intercept):
            raise RuntimeError('Fitted coefficients are not finite')
        ranker, score_type = 'assay_feedback_binary_morgan_logistic', 'logit'
    elif training['measured_actives']:
        references, _, _ = _reference_matrix((), sorted(chemistry), ())
        active_scores = ActiveScores() if stream_shards is None else stream_shards.active_scores
        ranker, score_type = 'assay_feedback_morgan_tanimoto', 'tanimoto'
    else:
        ranker, score_type = 'assay_feedback_morgan_maxmin', 'none'
        training.update(maxmin_seed=DIVERSITY_SEED, maxmin_negative_anchors=len(chemistry))
    diverse = not training['measured_actives']
    snapshot = None
    if diverse and cold_cache is not None:
        from assay_cold_cache import Snapshot
        snapshot = Snapshot(cold_cache, metadata, DIVERSITY_SEED)
        excluded = 0
        if ids:
            for shard in range(metadata['shards']):
                entries = _read_shard(cache, metadata, shard, fields='ids')['ids']
                mask = _eligible_rows(entries, ids.keys())
                if mask is not None:
                    excluded += len(entries) - int(mask.sum())
    limit = min(pool_limit, metadata['rows'])
    # A diverse first batch needs broader coverage than the head of a ranked list.
    # Double the pool only when exclusions or scaffold constraints leave a gap.
    size, scans = min(limit, max(4096 if diverse else 512, 8 * keep)), 0
    pair_model = None
    linear_scores = None
    strict_details = {}
    shard_ends = [] if strict else None
    if strict:
        from assay_bit_pairs import PAIR_GATE, PAIR_MAX_TRAINING_ROWS, PAIR_MIN_SCAFFOLDS, pair_logits

        wanted = min(limit, max(keep, 4096 if diverse else PAIR_GATE))
        size = min(limit, 2 * wanted if chemistry else wanted)
        strict_details = dict(policy='strict', active_scaffold_groups=novelty.active_groups,
                              bit_pairs_requested=bit_pairs, reranked=False)
        if bit_pairs and keep > PAIR_GATE:
            strict_details['pair_batch_limit'] = PAIR_GATE
        elif bit_pairs and novelty.active_groups >= PAIR_MIN_SCAFFOLDS and model is not None:
            features, labels = retained['training']
            if features.shape[0] <= PAIR_MAX_TRAINING_ROWS:
                pair_model = features, labels
            else:
                strict_details['pair_training_limit'] = PAIR_MAX_TRAINING_ROWS
    use_cold_index = strict and diverse and bool(chemistry) and source is None and source_index is not None
    while True:
        if shard_ends is not None:
            shard_ends.clear()
        indexed = cached_cores = None
        cached = snapshot.candidates(ids, size) if snapshot is not None else None
        if cached is not None:
            visited, pool_rows = metadata['rows'], len(cached)
            eligible, exact_measured, duplicate = snapshot.unique_pool(cached, chemistry)
            if use_cold_index:
                smiles = {snapshot.ids[i]: snapshot.smiles[i] for i in cached}
                if len(smiles) == len(cached):
                    cached_cores = cold_profiles(source_index, metadata, smiles)
        elif diverse:
            top, visited, excluded = diversity_pool(cache, metadata, ids, size, shard_ends=shard_ends)
        else:
            top, visited, excluded = score_pool(cache, metadata, coefficient, intercept, ids, size,
                                               references=references, read=read, read_ranked=read_ranked,
                                               shard_ends=shard_ends, active_scores=active_scores)
        if cached is None:
            if not diverse and source is None and source_index is not None:
                from assay_chemistry_index import lookup
                indexed = lookup(source_index, metadata, set(top[0]), ids, parse)
            library = None if indexed is not None else locate_structures(
                source, metadata['source_sha256'], top[0], ids, source_index=source_index, parse=parse)
            if use_cold_index:
                indexed = cold_profiles(source_index, metadata, {key: library[key] for key in top[0]})
            eligible, exact_measured, duplicate = unique_pool(top, library, chemistry, parse=parse, indexed=indexed)
            pool_rows = len(top[0])
        scans += 1
        exhausted = pool_rows == visited - excluded
        if strict:
            if cached is not None and chemistry:
                for shard in range(metadata['shards']):
                    count = len(_read_shard(cache, metadata, shard, fields='ids')['ids'])
                    shard_ends.append(count + (shard_ends[-1] if shard_ends else 0))
            eligible, candidate_bits, same_core, neighbor = novelty.eligible(
                eligible, wanted, indexed=indexed is not None, snapshot=snapshot if cached is not None else None,
                load_shard=lambda shard: read(cache, metadata, shard), shard_ends=shard_ends, cached_cores=cached_cores)
            if len(eligible) < wanted and not exhausted and size < limit:
                size = min(2 * size, limit)
                continue
            strict_details.update(gate_rows=len(eligible), excluded_measured_scaffolds=same_core,
                                  excluded_measured_neighbors=neighbor)
            if pair_model is not None and eligible:
                features, labels = pair_model
                logits = pair_logits(features, labels, candidate_bits, assay_classifier)
                order = np.lexsort(([row[2] for row in eligible], -logits))
                linear_scores = {row[0]: float(row[1]) for row in eligible}
                eligible = [(eligible[i][0], float(logits[i]), *eligible[i][2:]) for i in order]
                ranker, score_type = 'assay_feedback_morgan_bit_pairs', 'pair_logit'
                strict_details['reranked'] = True
        target = min(keep, len(eligible))
        if diverse:
            if strict or exhausted or size == limit or target == keep:
                # For a short or absent snapshot, MaxMin uses the authoritative
                # SMILES, never an unchecked copy of the candidate shard bits.
                indexed_bits = (cold_bits(library[row[0]]) for row in eligible) if indexed is not None else None
                selected = diverse_picks(eligible, chemistry, target, snapshot if cached is not None else None,
                                         indexed_bits=indexed_bits)
                novel = 0
                if cached is not None:
                    selected_ids = {row[0] for row in selected}
                    source_rows = locate_structures(source, metadata['source_sha256'], selected_ids, ids,
                                                    source_index=source_index, parse=parse)
                    if any(snapshot.smiles[i] != source_rows[snapshot.ids[i]] for i in cached
                           if snapshot.ids[i] in selected_ids):
                        raise ValueError('Cold assay cache SMILES disagree with the selected source rows')
                break
        else:
            selected, novel = acquire(eligible, active_scaffolds, target, indexed=indexed is not None)
            quota = target - math.ceil(.8 * target)
            if strict or exhausted or size == limit or (target == keep and novel == quota):
                break
        size = min(2 * size, limit)
    ranked = tuple([entry[column] for entry in selected] for column in range(3))
    result = _ranking(metadata, visited, ranked, start, ranker=ranker,
                      score_type=score_type, requested=keep, scored_pool_rows=pool_rows, pool_limit=pool_limit,
                      score_passes=scans, pool_exhausted=exhausted, excluded_measured_id_rows=excluded,
                      excluded_measured_structures_in_pool=exact_measured, excluded_duplicates_in_pool=duplicate,
                      acquired_novel_scaffolds=novel,
                      target_novel_scaffolds=0 if diverse else keep - math.ceil(.8 * keep),
                      **training)
    for entry, (_, _, _, core, route) in zip(result['top'], selected, strict=True):
        entry.update(scaffold=core, acquisition=route)
        if linear_scores is not None:
            entry['linear_score'] = linear_scores[entry['id'].encode()]
    if strict:
        result['novelty'] = strict_details
    return result


def stream_batches(args):
    shards = StreamShards()
    parse = lru_cache(maxsize=4096)(parse_molecule)
    cold_bits = lru_cache(maxsize=8192)(cold_fingerprint)
    failed = False
    for payload in sys.stdin.buffer:
        if not payload.strip():
            continue
        try:
            result = next_batch(args.source, args.cache, payload, args.keep,
                                args.pool_limit or max(50000, args.keep), source_index=args.source_index,
                                cold_cache=args.cold_cache, stream_shards=shards, parse=parse, cold_bits=cold_bits,
                                strict_novelty=args.strict_novelty, bit_pairs=args.bit_pairs)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
            result = {'error': str(error)}
            failed = True
        print(json.dumps(result, allow_nan=False, separators=(',', ':')), flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_argument(parser)
    parser.add_argument('--cache', type=Path, required=True, help='existing fingerprint_screen.py build directory')
    known = parser.add_mutually_exclusive_group(required=True)
    known.add_argument('--known', '--measurements', type=Path,
                       help='JSON with id, smiles and active per measured compound, or an empty compounds list')
    known.add_argument('--stream', action='store_true', help='read and return one JSON object per line on a shared worker')
    parser.add_argument('--cold-cache', type=Path, help='reuse chemistry for selection before the first measured active')
    parser.add_argument('--strict-novelty', action='store_true',
                        help='exclude measured scaffolds and Morgan neighbors at Tanimoto 0.55 or higher')
    parser.add_argument('--bit-pairs', action='store_true',
                        help='with strict novelty, rerank after finding actives on five scaffolds')
    parser.add_argument('--keep', type=integer, default=100, help='requested batch size (default 100)')
    parser.add_argument('--pool-limit', type=integer,
                        help='maximum candidate rows for structure selection (default at least 50,000)')
    parser.add_argument('--out', type=Path, help='write a new JSON shortlist; defaults to stdout')
    args = parser.parse_args()
    if args.stream:
        if args.out is not None:
            parser.error('--stream returns results on standard output')
        return stream_batches(args)
    try:
        result = next_batch(args.source, args.cache, args.known, args.keep,
                            args.pool_limit or max(50000, args.keep), source_index=args.source_index,
                            cold_cache=args.cold_cache, strict_novelty=args.strict_novelty, bit_pairs=args.bit_pairs)
        payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
        if args.out is None:
            print(payload, end='')
        else:
            with args.out.open('x') as stream:
                stream.write(payload)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
