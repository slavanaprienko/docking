#!/usr/bin/env python3
"""Cache 2D molecular features for learned ranking, similarity and diverse sampling."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import heapq
from itertools import batched, islice, repeat
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from scipy import sparse

if __package__:
    from . import fingerprint_cache as cache_io
else:
    import fingerprint_cache as cache_io

RADIUS = cache_io.RADIUS
FEATURES = cache_io.FEATURES
SHARD_ROWS = cache_io.SHARD_ROWS
_cache_metadata = cache_io.metadata
_read_shard = cache_io.read_shard


def fit(known, weights):
    from rdkit import Chem
    from sklearn.linear_model import LogisticRegression

    from activity_ranking import LR, get_label, morgan_generator, sparse_fp

    start = perf_counter()
    training = json.loads(known.read_text())
    molecules, labels = [], []
    seen = {}
    for row in training['compounds']:
        molecule = Chem.MolFromSmiles(row['smiles'])
        if molecule is None:
            raise ValueError(f"Invalid SMILES for {row['id']}")
        label = get_label(row)
        canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
        if canonical in seen:
            if seen[canonical] != label:
                raise ValueError(f"Conflicting measured labels for {row['id']}")
            continue
        seen[canonical] = label
        molecules.append(molecule)
        labels.append(label)
    if len(set(labels)) != 2:
        raise ValueError('Training requires both measured actives and measured inactives')
    matrix = sparse_fp(molecules, morgan_generator(), counts=True)
    model = LogisticRegression(**LR).fit(matrix, labels)
    source = sha256(known.read_bytes()).hexdigest()
    with weights.open('xb') as output:
        np.savez(output, coef=model.coef_[0], intercept=model.intercept_[0],
                 source_sha256=source, features=FEATURES, radius=RADIUS, include_chirality=False)
    return dict(training_compounds=len(labels), active=sum(labels), inactive=len(labels) - sum(labels),
                source_sha256=source, weights=str(weights), wall_seconds=perf_counter() - start)


def _morgan_generator():
    # A learned scan needs only the cached counts, so leave RDKit unloaded there.
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(
        radius=RADIUS, fpSize=FEATURES, includeChirality=False
    )


# Conservative subset without marked stereo, explicit hydrogen atoms, atom
# numbers, isotopes, coordinates, query syntax or extensions. The ordinary
# parser remains authoritative for the rest, including all parse failures.
_PLAIN_MORGAN = re.compile(r'(?:[BCFINOPSclnopsr0-9#%()=+-]|\[[CNOSnsc](?:H[1-3]?)?[+-]?\])+')


def _count_parser():
    from rdkit import Chem, rdBase

    ordinary = Chem.MolFromSmiles
    if rdBase.rdkitVersion != '2023.09.5' or not Chem.GetUseLegacyStereoPerception():
        return ordinary

    def parse(smiles):
        if _PLAIN_MORGAN.fullmatch(smiles):
            # Morgan counts exclude chirality. Full sanitation supplies all
            # graph, charge, hydrogen, ring and bond inputs. Avoid the
            # parser's final stereo/CIP assignment on unmarked graphs.
            try:
                mol = ordinary(smiles, sanitize=False)
                if mol is not None:
                    Chem.SanitizeMol(mol)
                    return mol
            except (ValueError, RuntimeError):
                pass
        return ordinary(smiles)

    return parse


def make_shard(lines):
    from rdkit import RDLogger

    RDLogger.DisableLog('rdApp.error')
    RDLogger.DisableLog('rdApp.warning')
    generator = _morgan_generator()
    parse = _count_parser()
    ids, indptr, columns, counts = [], [0], [], []
    rejects = 0
    for line in lines:
        fields = line.split()
        molecule = parse(fields[0]) if len(fields) == 2 else None
        if molecule is None:
            rejects += 1
            continue
        fingerprint = generator.GetCountFingerprint(molecule).GetNonzeroElements()
        ids.append(fields[1].encode())
        columns.extend(fingerprint)
        counts.extend(fingerprint.values())
        indptr.append(len(columns))
    count_type = np.uint16 if max(counts, default=0) <= np.iinfo(np.uint16).max else np.uint32
    return (
        dict(ids=np.asarray(ids, dtype='S'), indptr=np.asarray(indptr, dtype=np.int32),
             indices=np.asarray(columns, dtype=np.uint16), counts=np.asarray(counts, dtype=count_type)),
        rejects,
    )


def _write_shard(path, raw):
    shard, rejected = make_shard(raw.decode().splitlines())
    if len(shard['ids']) > SHARD_ROWS:
        raise ValueError('Use one SMILES and ID per line')
    size = cache_io.write_packed(path, shard)
    return len(shard['ids']), rejected, len(shard['counts']), size


def build(source, cache, workers):
    """Number segments in source order and let workers write them independently."""
    from rdkit import rdBase

    cache.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    rows = rejected = shards = pairs = size = 0
    digest = sha256()
    with source.open('rb') as stream, ProcessPoolExecutor(max_workers=workers) as executor:
        pending = set()
        reading = True
        while reading or pending:
            while reading and len(pending) < 3 * workers:
                raw = b''.join(islice(stream, SHARD_ROWS))
                if not raw:
                    reading = False
                    break
                digest.update(raw)
                pending.add(executor.submit(_write_shard, cache / f'{shards:06d}.seg', raw))
                shards += 1
            if pending:
                ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    accepted, failures, occupied, written = future.result()
                    rows += accepted
                    rejected += failures
                    pairs += occupied
                    size += written
    if not rows:
        raise ValueError(f'No valid structures in {source}')
    result = {
        'rows': rows, 'invalid_or_malformed': rejected, 'shards': shards,
        'nonzero_features': pairs, 'rdkit_version': rdBase.rdkitVersion,
        'features': FEATURES, 'radius': RADIUS, 'include_chirality': False,
        'source_sha256': digest.hexdigest(), 'workers': workers,
        'wall_seconds': perf_counter() - start, 'bytes_on_disk': size,
    }
    manifest = dict(result, format=cache_io.FORMAT)
    (cache / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return result


def take_best(scores, ordinal, count):
    if len(scores) <= count:
        return np.lexsort((ordinal, -scores))
    cutoff = np.partition(scores, len(scores) - count)[-count]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)
    if len(tied) > count - len(better):
        tied = tied[np.argsort(ordinal[tied], kind='stable')[:count - len(better)]]
    eligible = np.concatenate((better, tied))
    return eligible[np.lexsort((ordinal[eligible], -scores[eligible]))]


def _merge_top(previous, ids, scores, ordinal, keep):
    best = take_best(scores, ordinal, keep)
    current = ids[best], scores[best], ordinal[best]
    if previous is None:
        return current
    ids, scores, ordinal = (np.concatenate(values) for values in zip(previous, current, strict=True))
    best = take_best(scores, ordinal, keep)
    return ids[best], scores[best], ordinal[best]


class _TopK:
    """Prune candidates in source order so ties survive across shard boundaries."""

    def __init__(self, keep):
        if keep < 1:
            raise ValueError('keep must be positive')
        self.keep = keep
        self.parts = []
        self.rows = 0

    def add(self, ids, scores, ordinal):
        if not len(ids):
            return
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite fingerprint scores. Check coefficient magnitudes.')
        self.parts.append((ids, scores, ordinal))
        self.rows += len(ids)
        if self.rows >= max(2 * self.keep, 32768):
            self.parts = [self._prune()]
            self.rows = self.keep

    def _prune(self):
        ids, scores, ordinal = (np.concatenate(values) for values in zip(*self.parts, strict=True))
        if len(scores) <= self.keep:
            return ids, scores, ordinal
        cutoff = np.partition(scores, len(scores) - self.keep)[-self.keep]
        eligible = scores > cutoff
        # Ascending source ordinals survive masking, even for filtered shards.
        needed = self.keep - np.count_nonzero(eligible)
        eligible[np.flatnonzero(scores == cutoff)[:needed]] = True
        return ids[eligible], scores[eligible], ordinal[eligible]

    def cutoff(self):
        scores = np.concatenate([part[1] for part in self.parts])
        scores.partition(-self.keep)
        return scores[-self.keep]

    def finish(self):
        if not self.parts:
            return [], [], []
        ids, scores, ordinal = self._prune()
        order = np.lexsort((ordinal, -scores))
        return ids[order], scores[order], ordinal[order]


def _ranking(metadata, visited, top, start, *, elapsed=None, **details):
    if visited != metadata['rows']:
        raise ValueError('Fingerprint cache row count disagrees with manifest')
    if elapsed is None:
        elapsed = perf_counter() - start
    ids, scores, indices = top
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate shortlist IDs. Use a unique ID for each library entry.')
    return {
        'rows': visited, 'returned': len(ids), 'wall_seconds': elapsed,
        'rows_per_second': visited / elapsed, 'cache_source_sha256': metadata['source_sha256'],
        **details,
        'top': [{'id': item.decode(), 'score': float(score) if score is not None else None,
                 'row_index': int(index) + 1}
                for item, score, index in zip(ids, scores, indices, strict=True)],
    }


def _check_columns(block):
    """Check strictly increasing column indices within every nonempty CSR row."""
    cols, ptr = block.indices, block.indptr
    unordered = cols[1:] <= cols[:-1]
    # Each row may restart at column zero. Only omit comparisons across rows.
    unordered[ptr[1:-1] - 1] = False
    if unordered.any():
        raise ValueError('Expected sorted, unique fingerprint bit indices')


def _eligible_rows(ids, excluded, *, entries=None):
    """Return a row mask only if this shard contains IDs to exclude."""
    if not excluded:
        return None
    if entries is None:
        entries = ids.tolist()
    if excluded.isdisjoint(entries):
        return None
    return ~np.fromiter(map(excluded.__contains__, entries), dtype=bool, count=len(ids))


def _read_weights(weights):
    """Read a frozen model and hash the exact bytes used for scoring."""
    raw = weights.read_bytes()
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as model:
            coefficient = model['coef'].astype(np.float64)
            intercept = float(model['intercept'].item())
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid fingerprint weights in {weights}') from error
    if coefficient.shape != (FEATURES,) or not np.isfinite(coefficient).all() or not np.isfinite(intercept):
        raise ValueError(f'{weights} must contain {FEATURES} finite coefficients and one finite intercept')
    return coefficient, intercept, sha256(raw).hexdigest()


class _PanelFilter:
    """Reject only rows that cannot reach a panel's exact top-k cutoffs."""

    def __init__(self, models, rows, keep):
        # Start with scalar products. A large initial sample gives useful
        # cutoffs, and avoids any matrix setup on small panels or libraries.
        self.refresh = max(16384, 16 * keep)
        self.enabled = 16 <= len(models) <= 128 and rows >= 4 * self.refresh
        if not self.enabled:
            return
        self.weights = np.column_stack([m[0] for m in models])
        self.bias = np.array([m[1] for m in models])
        self.flat = self.weights.T.copy().ravel()
        scale = np.maximum(np.abs(self.weights).max(axis=0), np.maximum(1., np.abs(self.bias)))
        # With <=2,048 terms, counts <=32 and the bias, absolute terms sum
        # to <=65,537 * scale. The two FP64 products each use <=4,097 rounded
        # operations: their difference is <2**-23 * scale, including fused
        # vs separate operations. Use extra slack and exclude extreme weights.
        self.enabled = scale.max() <= 2.**900
        self.margin = scale * 2.**-20
        self.cutoff = None

    def add(self, block, ids, ordinal, tops):
        if not self.enabled or not 0 < len(ids) <= 8192 or not block.nnz or block.data.max() > 32:
            return False
        if ordinal[0] >= self.refresh:
            # The kth score seen so far can only rise. Refresh periodically.
            with np.errstate(under='ignore'):
                lower = np.array([top.cutoff() for top in tops]) - self.margin
                self.cutoff = np.nextafter(lower, -np.inf)
            self.refresh = 2 * ordinal[0]
        if self.cutoff is None:
            return False
        estimates = block @ self.weights
        estimates += self.bias
        if not np.isfinite(estimates).all():
            self.enabled = False
            return False
        possible = estimates >= self.cutoff
        if np.count_nonzero(possible) > possible.size // 4:
            # Dense matches and broad ties are faster on the scalar path.
            self.enabled = False
            return False
        hits = np.flatnonzero(possible.T)
        if not len(hits):
            return True
        models, rows = np.divmod(hits, len(ids))
        if np.diff(block.indptr)[rows].sum() > 2**21:
            return False
        # Limit temporary copies when many models select the same rows.
        exact = np.empty(len(rows))
        for lo in range(0, len(rows), 4096):
            section = slice(lo, lo + 4096)
            exact[section] = self._replay(block, rows[section], models[section])
        start = 0
        for top, end in zip(tops, np.cumsum(np.bincount(models, minlength=len(tops))), strict=True):
            if end > start:
                chosen = rows[start:end]
                top.add(ids[chosen], exact[start:end], ordinal[chosen])
            start = end
        return True

    def _replay(self, block, rows, models):
        # Replay every possible winner with the original scalar CSR product.
        # Shift each row's columns into its model's part of the flat vector.
        # No term is dropped, reordered or combined across rows.
        selected = block[rows]
        offsets = (models * FEATURES).astype(np.int32)
        selected.indices += np.repeat(offsets, np.diff(selected.indptr))
        replay = sparse.csr_matrix((selected.data, selected.indices, selected.indptr),
                                   shape=(len(rows), len(self.flat)))
        return replay @ self.flat + self.bias[models]


def scan_many(cache, weights, keep):
    """Yield one ordinary shortlist per weight file in input order after a single pass."""
    start = perf_counter()
    metadata = _cache_metadata(cache)
    requested = [_read_weights(path) for path in weights]
    # Identical model files share arithmetic and selection. Preserve every
    # request and construct an independent result in the original order.
    unique = {model[2]: model for model in requested}
    models = list(unique.values())
    if not models:
        raise ValueError('Specify one or more weight files')
    tops = [_TopK(keep) for _ in models]
    panel_filter = _PanelFilter(models, metadata['rows'], keep)
    visited = 0
    for index in range(metadata['shards']):
        data = _read_shard(cache, metadata, index, fields='counts')
        ids, counts = data['ids'], data['counts']
        if len(models) > 1 and counts.itemsize <= 4:
            # Convert exact integer counts once for all double-precision products.
            counts = counts.astype(np.float64)
        block = sparse.csr_matrix((counts, data['indices'], data['indptr']),
                                  shape=(len(ids), FEATURES))
        _check_columns(block)
        ordinal = np.arange(visited, visited + len(ids))
        visited += len(ids)
        with np.errstate(over='ignore', invalid='ignore'):
            if panel_filter.add(block, ids, ordinal, tops):
                continue
            for top, (coefficient, intercept, _) in zip(tops, models, strict=True):
                top.add(ids, block @ coefficient + intercept, ordinal)
    ranked = {key: top.finish() for key, top in zip(unique, tops, strict=True)}
    del tops
    elapsed = perf_counter() - start
    for _, _, digest in requested:
        yield _ranking(metadata, visited, ranked[digest], start, elapsed=elapsed,
                       ranker='morgan_count_linear', weights_sha256=digest)


def scan(cache, weights, keep):
    return next(scan_many(cache, [weights], keep))


def _shortlist_json(result):
    """Format flat shortlist rows in batches, preserving the original two-space JSON."""
    rows = result['top']
    if not rows or next(reversed(result)) != 'top':
        return json.dumps(result, indent=2, allow_nan=False) + '\n'
    # The top array is the last field of a ranking. Leave its opening bracket in place.
    header = json.dumps(dict(result, top=[]), indent=2, allow_nan=False)
    pieces = [header.removesuffix(']\n}') + '\n']
    # Without indent, the standard JSON encoder can encode all strings and
    # numbers in a batch at once. A literal newline cannot occur in an encoded
    # string, so this separator between objects is safe even for unusual IDs.
    separator = ',\n      '
    batch_size = 1024
    for start in range(0, len(rows), batch_size):
        if start:
            pieces.append(',\n')
        batch = json.dumps(rows[start:start + batch_size], separators=(separator, ': '), allow_nan=False)
        # Strip the opening [{ and closing }] before indenting each row object.
        body = batch[2:-2].replace('}' + separator + '{', '\n    },\n    {\n      ')
        pieces.extend(('    {\n      ', body, '\n    }'))
    pieces.append('\n  ]\n}\n')
    return ''.join(pieces)


def panel(cache, weights, keep, out_dir):
    """Publish separate shortlists and an ordered manifest in a new directory."""
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f'Output directory already exists: {out_dir}')
    start = perf_counter()
    paths = list(weights)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as scratch:
        staged = Path(scratch) / 'results'
        staged.mkdir()
        entries = []
        results = scan_many(cache, paths, keep)
        for i, (path, result) in enumerate(zip(paths, results, strict=True), 1):
            name = f'{i:06d}.json'
            (staged / name).write_text(_shortlist_json(result))
            entries.append(dict(shortlist=name, weights=str(path),
                                weights_sha256=result['weights_sha256']))
        manifest = dict(cache_source_sha256=result['cache_source_sha256'], rows=result['rows'],
                        returned_per_model=result['returned'], models=entries,
                        wall_seconds=perf_counter() - start)
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f'Output directory already exists: {out_dir}')
        staged.rename(out_dir)
    return manifest


def _reference_records(references, smiles, ccd):
    """Yield (SMILES, optional matching library ID, source) for each reference."""
    for path in references:
        with Path(path).open(encoding='utf-8') as source:
            for line_number, line in enumerate(source, 1):
                fields = line.split()
                if not fields or fields[0].startswith('#'):
                    continue
                location = f'{path} line {line_number}'
                if len(fields) > 2:
                    raise ValueError(f'Expected SMILES and optional ID at {location}')
                yield fields[0], fields[1] if len(fields) == 2 else None, location
    for i, value in enumerate(smiles, 1):
        yield value, None, f'--smiles argument {i}'
    for path in ccd:
        yield _ccd_reference(path)


def _ccd_reference(path):
    """Prefer the first valid canonical SMILES in a single-component CCD file."""
    import gemmi
    from rdkit import Chem

    document = gemmi.cif.read(str(path))
    if len(document) != 1:
        raise ValueError(f'{path} must contain a single CCD component')
    block = document.sole_block()
    table = block.find('_pdbx_chem_comp_descriptor.', ['type', 'descriptor', '?comp_id'])
    ids = {row.str(2) for row in table if row.has(2)}
    if cid := block.find_value('_chem_comp.id'):
        ids.add(gemmi.cif.as_string(cid))
    ids.discard('')
    if len(ids) > 1:
        raise ValueError(f'{path} contains multiple component IDs')
    for kind in ('SMILES_CANONICAL', 'SMILES'):
        for row in table:
            if row.str(0).upper() == kind:
                value = row.str(1).strip()
                if value and Chem.MolFromSmiles(value) is not None:
                    return value, next(iter(ids), None), str(path)
    raise ValueError(f'No usable CCD SMILES descriptor in {path}. Provide --smiles instead.')


def _reference_matrix(references, smiles, ccd, *, generator=None):
    from rdkit import Chem

    if generator is None:
        generator = _morgan_generator()
    digest = sha256()
    ids, fingerprints = set(), set()
    columns, offsets = [], [0]
    records = 0
    for value, identifier, source in _reference_records(references, smiles, ccd):
        molecule = Chem.MolFromSmiles(value) if len(value.split()) == 1 else None
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError(f'Invalid reference SMILES at {source}')
        if identifier is not None:
            ids.add(identifier.encode())
        digest.update(json.dumps([value, identifier]).encode() + b'\n')
        records += 1
        if hasattr(generator, 'GetFingerprintAsNumPy'):
            features = tuple(np.flatnonzero(generator.GetFingerprintAsNumPy(molecule)).tolist())
        else:
            features = tuple(generator.GetFingerprint(molecule).GetOnBits())
        if features not in fingerprints:
            fingerprints.add(features)
            columns.extend(features)
            offsets.append(len(columns))
    if not records:
        raise ValueError('Specify one or more references via --references, --smiles or --ccd')
    refs = sparse.csr_matrix((np.ones(len(columns), dtype=np.int16), columns, offsets),
                             shape=(len(fingerprints), FEATURES))
    details = dict(references=records, reference_ids=len(ids), distinct_fingerprints=len(fingerprints),
                   references_sha256=digest.hexdigest())
    return refs, ids, details


def _binary_block(data, rows):
    # Counts are unnecessary. The cache stores each occupied bit exactly once.
    cols, ptr = data['indices'], data['indptr']
    if (ptr.shape != (rows + 1,) or cols.ndim != 1 or ptr[0] != 0 or ptr[-1] != len(cols)
            or (ptr[1:] <= ptr[:-1]).any() or (cols < 0).any() or (cols >= FEATURES).any()):
        raise ValueError('Malformed fingerprint cache shard')
    block = sparse.csr_matrix((np.ones(len(cols), dtype=np.int16), cols, ptr),
                              shape=(rows, FEATURES))
    _check_columns(block)
    return block


def _packed_references(references):
    if not 24 <= references.shape[0] <= 16384:
        return None
    try:
        if __package__:
            from .packed_tanimoto import PackedReferences
        else:
            from packed_tanimoto import PackedReferences
    except ModuleNotFoundError as error:
        if error.name and error.name.rsplit('.', 1)[-1] == 'packed_tanimoto':
            return None
        raise
    return PackedReferences.prepare(references)


class _TanimotoRanker:
    """Score binary shards with exact integer overlaps and bounded dense references."""

    def __init__(self, references):
        self.references = references
        self.packed = _packed_references(references)
        self.cutoff = 0
        self.refresh = 0
        self.card = np.diff(references.indptr)
        self.single = references.toarray()[0] if references.shape[0] == 1 else None
        # Keep up to 8 MiB of transposed references between shards.
        dense_size = references.shape[0] * references.shape[1] * references.dtype.itemsize
        self.prepared = (tuple(self._batches())
                         if self.packed is None and self.single is None and dense_size <= (8 << 20) else ())

    def _batches(self):
        for start in range(0, self.references.shape[0], 64):
            stop = start + 64
            matrix = self.references[start:stop].T.toarray(order='C')
            yield self.card[start:stop], matrix

    def __call__(self, block):
        if self.packed is not None:
            return self.packed.score(block)
        card = np.diff(block.indptr)
        if self.single is not None:
            overlap = block @ self.single
            return overlap / (card + self.card[0] - overlap)
        best = np.zeros(block.shape[0])
        for reference_card, matrix in self.prepared or self._batches():
            # Binary overlaps are at most FEATURES, so the int16 sum is exact.
            overlap = block @ matrix
            union = card[:, None] + reference_card - overlap
            np.maximum(best, (overlap / union).max(axis=1), out=best)
        return best

    def shortlist_cutoff(self, top, visited):
        if (self.packed is not None and visited >= max(16384, 8 * top.keep, self.refresh)
                and top.rows >= top.keep):
            # Round down below the exact cutoff established by eligible rows.
            self.cutoff = max(0, int(256 * top.cutoff()) - 1)
            self.refresh = visited * 2
        return self.cutoff

    def at_cutoff(self, block, cutoff):
        return self.packed.score(block, cutoff) if self.packed is not None else self(block)

    def shortlist_scores(self, block, top, visited):
        return self.at_cutoff(block, self.shortlist_cutoff(top, visited))


def _nearest_tanimoto(block, references):
    """Exact binary Tanimoto for a single block."""
    return _TanimotoRanker(references)(block)


class _SimilarityScan:
    def __init__(self, generator, keep, *, references=(), smiles=(), ccd=(),
                 include_reference_ids=False):
        refs, ids, self.details = _reference_matrix(references, smiles, ccd, generator=generator)
        self.rank = _TanimotoRanker(refs)
        self.top = _TopK(keep)
        self.exclude_ids = set() if include_reference_ids else ids
        self.include_reference_ids = include_reference_ids
        self.excluded = 0

    def add(self, ids, ordinal, scores, entries):
        mask = _eligible_rows(ids, self.exclude_ids, entries=entries)
        if mask is not None:
            self.excluded += len(ids) - int(mask.sum())
            ids, scores, ordinal = ids[mask], scores[mask], ordinal[mask]
        self.top.add(ids, scores, ordinal)


def similarity_many(cache, keep, reference_sets, *, workers=1):
    """Yield independent nearest-reference shortlists after one library pass."""
    start = perf_counter()
    metadata = _cache_metadata(cache)
    if keep < 1:
        raise ValueError('keep must be positive')
    if workers < 1:
        raise ValueError('workers must be positive')
    generator = _morgan_generator()
    scans = [_SimilarityScan(generator, keep, **options) for options in reference_sets]
    if not scans:
        raise ValueError('Specify one or more reference sets')
    shared_ids = sum(bool(scan.exclude_ids) for scan in scans) > 1
    visited = 0

    def score_shard(shard, cutoffs):
        data = _read_shard(cache, metadata, shard, fields='binary')
        ids = data['ids']
        block = _binary_block(data, len(ids))
        scores = [scan.rank.at_cutoff(block, cutoff) for scan, cutoff in zip(scans, cutoffs, strict=True)]
        return ids, scores

    width = min(workers, metadata['shards'])
    with ThreadPoolExecutor(max_workers=width) if width > 1 else nullcontext() as pool:
        for shards in batched(range(metadata['shards']), width):
            # These cutoffs come only from already committed rows. They are
            # conservative for every shard in the current parallel wave.
            cutoffs = tuple(scan.rank.shortlist_cutoff(scan.top, visited) for scan in scans)
            if pool is None:
                completed = (score_shard(shards[0], cutoffs),)
            else:
                completed = pool.map(score_shard, shards, repeat(cutoffs))
            # Commit in source order so equality at the kth score is stable.
            for ids, values in completed:
                ordinal = np.arange(visited, visited + len(ids))
                entries = ids.tolist() if shared_ids else None
                for scan, scores in zip(scans, values, strict=True):
                    scan.add(ids, ordinal, scores, entries)
                visited += len(ids)
    tops = [scan.top.finish() for scan in scans]
    elapsed = perf_counter() - start
    for scan, top in zip(scans, tops, strict=True):
        yield _ranking(metadata, visited, top, start, elapsed=elapsed,
                       ranker='nearest_morgan_tanimoto', excluded_rows=scan.excluded,
                       include_reference_ids=scan.include_reference_ids, **scan.details)


def similarity(cache, keep, *, references=(), smiles=(), ccd=(), include_reference_ids=False, workers=1):
    """Rank by nearest reference without fitting a model or using target labels."""
    options = dict(references=references, smiles=smiles, ccd=ccd,
                   include_reference_ids=include_reference_ids)
    return next(similarity_many(cache, keep, (options,), workers=workers))


def _reference_panel_targets(path):
    document = json.loads(path.read_text(encoding='utf-8'))
    targets = document.get('targets') if isinstance(document, dict) else None
    if not isinstance(targets, list) or not targets:
        raise ValueError(f'{path} must contain a nonempty targets array')
    names = set()
    for target in targets:
        name = target.get('id') if isinstance(target, dict) else None
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f'{path} requires a unique nonempty string ID for every target')
        names.add(name)
        options = dict(target)
        del options['id']
        include = options.pop('include_reference_ids', False)
        if not isinstance(include, bool) or options.keys() - {'references', 'smiles', 'ccd'}:
            raise ValueError(f'Invalid reference options for target {name}')
        for field, values in options.items():
            if not isinstance(values, list) or not all(isinstance(value, str) and value.strip()
                                                        for value in values):
                raise ValueError(f'Target {name} requires an array of strings for {field}')
            if field != 'smiles':
                options[field] = [path.parent / value for value in values]
        yield name, dict(options, include_reference_ids=include)


def similarity_panel(cache, targets, keep, out_dir, *, workers=1):
    """Publish one ordinary shortlist per named reference set."""
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f'Output directory already exists: {out_dir}')
    start = perf_counter()
    requested = list(_reference_panel_targets(targets))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as scratch:
        staged = Path(scratch) / 'results'
        staged.mkdir()
        entries = []
        results = similarity_many(cache, keep, (options for _, options in requested), workers=workers)
        for index, ((name, _), result) in enumerate(zip(requested, results, strict=True), 1):
            filename = f'{index:06d}.json'
            (staged / filename).write_text(_shortlist_json(result), encoding='utf-8')
            entries.append(dict(id=name, shortlist=filename, returned=result['returned'],
                                references_sha256=result['references_sha256']))
        report = dict(cache_source_sha256=result['cache_source_sha256'], rows=result['rows'],
                      targets=entries, wall_seconds=perf_counter() - start)
        (staged / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f'Output directory already exists: {out_dir}')
        staged.rename(out_dir)
    return report


def _reservoir(cache, metadata, pool_size, seed):
    """Keep the lowest seeded ID hashes. Read only IDs until the pool is final."""
    prefix = f'{seed}|'.encode()

    def candidates():
        visited = 0
        for shard in range(metadata['shards']):
            ids = _read_shard(cache, metadata, shard, fields='ids')['ids']
            for offset, item in enumerate(ids.tolist()):
                digest = sha256(prefix + item).digest()
                yield digest, item, visited + offset, shard, offset
            visited += len(ids)
        if visited != metadata['rows']:
            raise ValueError('Fingerprint cache row count disagrees with manifest')

    return heapq.nsmallest(pool_size, candidates())


def diverse(cache, keep, *, pool_size=20000, seed=42):
    """Select a reproducible, unscored MaxMin sample from a bounded hash reservoir."""
    from rdkit import DataStructs
    from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

    if not 1 <= keep <= pool_size <= 2**31 - 1:
        raise ValueError('Require 1 <= keep <= pool-size <= 2147483647')
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError('Seed must be between 0 and 2147483647')
    start = perf_counter()
    metadata = _cache_metadata(cache)
    pool = _reservoir(cache, metadata, pool_size, seed)
    sampled = perf_counter()
    by_shard = {}
    bits = [None] * len(pool)
    for position, (_, _, _, shard, offset) in enumerate(pool):
        by_shard.setdefault(shard, []).append((position, offset))
    for shard, rows in by_shard.items():
        data = _read_shard(cache, metadata, shard, fields='binary')
        block = _binary_block(data, len(data['ids']))
        # Materialize only the selected rows from this shard. RDKit stores
        # bit zero in the least significant position of each byte.
        offsets = [offset for _, offset in rows]
        dense = block[offsets].astype(np.uint8).toarray()
        packed = np.packbits(dense, axis=1, bitorder='little')
        for (position, _), row in zip(rows, packed, strict=True):
            bits[position] = DataStructs.CreateFromBinaryText(row.tobytes())
    ready = perf_counter()
    picks = MaxMinPicker().LazyBitVectorPick(bits, len(bits), min(keep, len(bits)), seed=seed)
    ids = [pool[i][1] for i in picks]
    indices = [pool[i][2] for i in picks]
    return _ranking(metadata, metadata['rows'], (ids, [None] * len(ids), indices), start,
                    ranker='morgan_maxmin', seed=seed, pool_size=len(pool), pool_limit=pool_size,
                    reservoir_seconds=sampled - start, fingerprint_seconds=ready - sampled,
                    maxmin_seconds=perf_counter() - ready)


def integer(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError('required a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    train = modes.add_parser('fit', help='fit a target ranker from measured activity labels')
    train.add_argument('--known', type=Path, required=True, help='JSON with id, smiles and active per compound')
    train.add_argument('--weights', type=Path, required=True)
    prepare = modes.add_parser('build', help='cache a two-column SMILES and ID file')
    prepare.add_argument('--source', type=Path, required=True)
    prepare.add_argument('--cache', type=Path, required=True)
    prepare.add_argument('--workers', type=integer, default=4)
    screen = modes.add_parser('scan', help='score cached fingerprints and retain a top-k shortlist')
    screen.add_argument('--cache', type=Path, required=True)
    screen.add_argument('--weights', type=Path, required=True)
    screen.add_argument('--keep', type=integer, default=1000)
    group = modes.add_parser('panel', help='score multiple frozen models in a single cache pass')
    group.add_argument('--cache', type=Path, required=True)
    group.add_argument('--weights', type=Path, action='append', required=True,
                       help='weight file, repeat for each model in output order')
    group.add_argument('--keep', type=integer, default=1000, help='maximum rows per model')
    group.add_argument('--out-dir', type=Path, required=True, help='new directory for shortlists and manifest')
    nearest = modes.add_parser('similarity', help='rank by maximum binary Morgan Tanimoto to references')
    nearest.add_argument('--cache', type=Path, required=True)
    nearest.add_argument('--keep', type=integer, default=1000)
    nearest.add_argument('--workers', type=integer, default=1, help='parallel scoring workers (default 1)')
    nearest.add_argument('--references', type=Path, action='append', default=[],
                         help='SMILES file with optional ID in column two, repeatable')
    nearest.add_argument('--smiles', action='append', default=[], help='single reference SMILES, repeatable')
    nearest.add_argument('--ccd', type=Path, action='append', default=[],
                         help='single-ligand CCD CIF with a SMILES descriptor, repeatable')
    nearest.add_argument('--include-reference-ids', action='store_true',
                         help='allow library IDs matching a reference ID into the shortlist')
    nearest_panel = modes.add_parser('similarity-panel', help='score several reference sets in one cache pass')
    nearest_panel.add_argument('--cache', type=Path, required=True)
    nearest_panel.add_argument('--targets', type=Path, required=True, help='JSON describing target IDs and references')
    nearest_panel.add_argument('--keep', type=integer, default=1000, help='maximum rows per target')
    nearest_panel.add_argument('--workers', type=integer, default=1, help='parallel scoring workers (default 1)')
    nearest_panel.add_argument('--out-dir', type=Path, required=True, help='new directory for shortlists and manifest')
    sample = modes.add_parser('diverse', help='seeded MaxMin sample from a bounded pool, no reference needed')
    sample.add_argument('--cache', type=Path, required=True)
    sample.add_argument('--keep', type=integer, default=1000)
    sample.add_argument('--pool-size', type=integer, default=20000,
                        help='maximum hash reservoir size, at least --keep (default 20000)')
    sample.add_argument('--seed', type=int, default=42, help='reservoir and MaxMin seed (default 42)')
    args = parser.parse_args()
    try:
        if args.mode == 'fit':
            result = fit(args.known, args.weights)
        elif args.mode == 'build':
            result = build(args.source, args.cache, args.workers)
        elif args.mode == 'scan':
            result = scan(args.cache, args.weights, args.keep)
        elif args.mode == 'panel':
            result = panel(args.cache, args.weights, args.keep, args.out_dir)
        elif args.mode == 'similarity':
            result = similarity(args.cache, args.keep, references=args.references,
                                smiles=args.smiles, ccd=args.ccd,
                                include_reference_ids=args.include_reference_ids, workers=args.workers)
        elif args.mode == 'similarity-panel':
            result = similarity_panel(args.cache, args.targets, args.keep, args.out_dir, workers=args.workers)
        else:
            result = diverse(args.cache, args.keep, pool_size=args.pool_size, seed=args.seed)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    if 'top' in result:
        print(_shortlist_json(result), end='')
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
