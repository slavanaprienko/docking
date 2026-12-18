"""Exact bulk fingerprints and reusable path features for 2D reranking."""

from contextlib import closing
from hashlib import sha256
from itertools import batched
import sqlite3

import numpy as np
from rdkit import DataStructs, rdBase
from scipy import sparse


def bulk_fingerprints(generator, molecules, workers):
    parallel = workers if len(molecules) >= 128 else 1
    bulk = getattr(generator, 'GetFingerprints', None)
    if bulk is None:
        return [generator.GetFingerprint(molecule) for molecule in molecules]
    return bulk(molecules, parallel)


def dense_fingerprints(packed, width):
    buffer = np.frombuffer(b''.join(packed), dtype=np.uint8).reshape(-1, width // 8)
    return np.unpackbits(buffer, axis=1, bitorder='little')


def _path_csr(packed, width):
    blocks = [sparse.csr_matrix(dense_fingerprints(chunk, width), dtype=np.float64)
              for chunk in batched(packed, 4096)]
    return sparse.vstack(blocks, format='csr') if len(blocks) > 1 else blocks[0]


def _path_features(generator, molecules, workers):
    return list(map(DataStructs.BitVectToBinaryText, bulk_fingerprints(generator, molecules, workers)))


def _cached_paths(cache, generator, molecules, smiles, width, workers, materialize):
    # Include the full generator configuration and chemical toolkit build in the key.
    recipe = '\n'.join(('path-v1', rdBase.rdkitVersion, rdBase.rdkitBuild, generator.GetInfoString()))
    prefix = sha256(recipe.encode()).digest()
    keys = [sha256(prefix + text.encode()).digest() for text in smiles]
    unique = dict(zip(keys, zip(molecules, smiles, strict=True), strict=True))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache, timeout=30)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS path_fingerprints ('
                   'key BLOB PRIMARY KEY, bits BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID')
        found = {}
        for chunk in batched(sorted(unique), 512):
            fields = ','.join('?' for _ in chunk)
            for key, bits, checksum in db.execute(
                    f'SELECT key, bits, checksum FROM path_fingerprints WHERE key IN ({fields})', chunk):
                if (isinstance(bits, bytes) and len(bits) == width // 8
                        and sha256(key + bits).digest() == checksum):
                    found[key] = bits
        missing = [key for key in unique if key not in found]
        if missing:
            needed = [unique[key] for key in missing]
            fresh = _path_features(generator, [mol if mol is not None else materialize(text)
                                               for mol, text in needed], workers)
            records = list(zip(missing, fresh, strict=True))
            with db:
                db.executemany('INSERT OR REPLACE INTO path_fingerprints VALUES (?, ?, ?)',
                               ((key, bits, sha256(key + bits).digest()) for key, bits in records))
            found.update(records)
    return [found[key] for key in keys], dict(hits=len(unique) - len(missing), misses=len(missing))


def path_fingerprints(generator, molecules, smiles, width, workers, cache=None, *, materialize=None):
    if cache is None:
        packed, stats = _path_features(generator, molecules, workers), None
    else:
        packed, stats = _cached_paths(cache, generator, molecules, smiles, width, workers, materialize)
    return _path_csr(packed, width), stats
