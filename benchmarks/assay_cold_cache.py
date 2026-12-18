#!/usr/bin/env python3
"""Build a reusable chemistry snapshot for deterministic cold assay batches."""

import argparse
import json
from os import fsync, link
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from rdkit import Chem, DataStructs, rdBase

from source_index import add_source_argument


def signature(metadata, seed):
    return {'version': 1, 'source_sha256': metadata['source_sha256'], 'rows': metadata['rows'], 'seed': seed,
            'rdkit': rdBase.rdkitVersion, 'legacy_stereo': Chem.GetUseLegacyStereoPerception()}


def build(source, source_index, fingerprint_cache, output, rows):
    from assay_next import (DIVERSITY_SEED, _cache_metadata, canonical_structure, diversity_pool,
                            locate_structures, morgan_generator)

    if output.exists():
        raise FileExistsError(output)
    start = perf_counter()
    metadata = _cache_metadata(fingerprint_cache)
    (ids, _, ordinal), visited, _ = diversity_pool(fingerprint_cache, metadata, {}, rows)
    if not ids:
        raise ValueError('Cannot build a cold assay cache without candidates')
    lookup = locate_structures(source, metadata['source_sha256'], ids, {}, source_index=source_index)
    bit_generator = morgan_generator()
    canonical, fingerprints = [], []
    smiles = [lookup[identity] for identity in ids]
    for identity, text in zip(ids, smiles, strict=True):
        molecule = Chem.MolFromSmiles(text.decode())
        if molecule is None:
            raise ValueError(f'Cached candidate {identity.decode()} has unusable SMILES in the source library')
        canonical.append(canonical_structure(molecule).encode())
        fingerprints.append(DataStructs.BitVectToBinaryText(bit_generator.GetFingerprint(molecule)))
    bits = np.frombuffer(b''.join(fingerprints), dtype=np.uint8).reshape(len(ids), 256)
    with TemporaryDirectory(prefix='.assay-cold-cache-', dir=output.parent) as directory:
        temporary = Path(directory) / 'snapshot.npz'
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, signature=json.dumps(signature(metadata, DIVERSITY_SEED)), ids=np.array(ids),
                                ordinal=np.array(ordinal, dtype=np.int64), canonical=np.array(canonical),
                                smiles=np.array(smiles), bits=bits)
            stream.flush()
            fsync(stream.fileno())
        link(temporary, output)
    return {'rows': visited, 'cached_rows': len(ids), 'source_sha256': metadata['source_sha256'],
            'bytes_on_disk': output.stat().st_size, 'wall_seconds': perf_counter() - start}


class Snapshot:
    def __init__(self, path, metadata, seed):
        try:
            with np.load(path, allow_pickle=False) as archive:
                identity = json.loads(archive['signature'].item())
                if identity != signature(metadata, seed):
                    raise ValueError('Cold assay cache differs in library identity or chemistry configuration')
                self.ids, self.ordinal, self.canonical, self.smiles, self.bits = (
                    archive[key] for key in ('ids', 'ordinal', 'canonical', 'smiles', 'bits'))
        except (KeyError, EOFError, TypeError, BadZipFile) as error:
            raise ValueError(f'Malformed cold assay cache {path}') from error
        n = self.ids.size
        if (not 0 < n <= metadata['rows'] or self.ordinal.shape != (n,) or
                self.ordinal.dtype.kind not in 'iu' or self.ordinal.min() < 0 or
                self.ordinal.max() >= metadata['rows'] or len(np.unique(self.ordinal)) != n or
                self.bits.dtype != np.uint8 or self.bits.shape != (n, 256) or
                any(a.shape != (n,) or a.dtype.kind != 'S' or np.any(a == b'')
                    for a in (self.ids, self.canonical, self.smiles))):
            raise ValueError(f'Malformed cold assay cache {path}')
        self.complete = n == metadata['rows']

    def candidates(self, excluded, limit):
        kept = [i for i, identity in enumerate(self.ids.tolist()) if identity not in excluded][:limit]
        return kept if len(kept) == limit or self.complete else None

    def unique_pool(self, rows, measured):
        eligible, seen, skipped, duplicate = [], set(), 0, 0
        for i in rows:
            canonical = self.canonical[i].decode()
            if canonical in measured:
                skipped += 1
            elif canonical in seen:
                duplicate += 1
            else:
                seen.add(canonical)
                eligible.append((self.ids[i], None, self.ordinal[i], i))
        return eligible, skipped, duplicate

    def fingerprints(self, eligible):
        return [DataStructs.CreateFromBinaryText(self.bits[row[3]].tobytes()) for row in eligible]

    def molecule(self, row):
        return Chem.MolFromSmiles(self.smiles[row[3]].decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_argument(parser)
    parser.add_argument('--cache', required=True, type=Path, help='existing fingerprint cache')
    parser.add_argument('--out', required=True, type=Path, help='new cold assay cache .npz file')
    parser.add_argument('--rows', type=int, default=8192, help='target cache size (default 8192)')
    args = parser.parse_args()
    if args.rows < 1:
        parser.error('--rows must be positive')
    try:
        result = build(args.source, args.source_index, args.cache, args.out, args.rows)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
