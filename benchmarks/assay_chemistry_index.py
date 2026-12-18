#!/usr/bin/env python3
"""Precompute exact canonical structures and scaffolds for a library snapshot."""

import argparse
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
from os import fsync, link
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from rdkit import Chem, rdBase

from source_index import FORMAT, _ambiguous, _record_hash


def signature(metadata):
    return json.dumps(dict(version=1, source_sha256=metadata['source_sha256'], rows=metadata['rows'],
                           rdkit=rdBase.rdkitVersion, legacy_stereo=Chem.GetUseLegacyStereoPerception()),
                      sort_keys=True, separators=(',', ':'))


def chemistry_hash(record, canonical, scaffold):
    return sha256(record + len(canonical).to_bytes(8, 'little') + canonical + scaffold).digest()[:16]


def connect_readonly(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA trusted_schema = OFF')
    return closing(db)


def validate_source(db, path, digest):
    if db.execute('PRAGMA application_id').fetchone() != (FORMAT,):
        raise ValueError(f'Unsupported SMILES snapshot format in {path}')
    if db.execute('SELECT source_sha256 FROM metadata LIMIT 2').fetchall() != [(digest,)]:
        raise ValueError(f'{path} differs from the source used to build the fingerprint cache')


def batches(identities):
    remaining = iter(sorted(identities))
    while batch := list(islice(remaining, 512)):
        yield batch, ','.join('?' for _ in batch)


def validated_record(source_digest, identity, smiles, checksum):
    if smiles is None and checksum is None:
        raise _ambiguous(identity)
    if not isinstance(smiles, bytes) or checksum != _record_hash(source_digest, identity, smiles):
        raise ValueError(f'Invalid SMILES snapshot record for ID {identity.decode()}')


def build(source_index, cache, output):
    from assay_next import canonical_structure, scaffold
    from fingerprint_cache import metadata, read_shard

    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    description = metadata(cache)
    source_hash = description['source_sha256']
    source_digest = bytes.fromhex(source_hash)
    written = 0
    with TemporaryDirectory(prefix='.assay-chemistry-index-', dir=output.parent) as directory:
        path = Path(directory) / 'snapshot'
        with closing(sqlite3.connect(path)) as db:
            with connect_readonly(source_index) as source:
                source.execute('BEGIN')
                validate_source(source, source_index, source_hash)
                source.backup(db)
            with db:
                db.execute('ALTER TABLE structures ADD COLUMN canonical BLOB')
                db.execute('ALTER TABLE structures ADD COLUMN scaffold BLOB')
                db.execute('ALTER TABLE structures ADD COLUMN chemistry_checksum BLOB')
                db.execute('CREATE TABLE assay_chemistry (signature TEXT NOT NULL)')
                for shard in range(description['shards']):
                    identities = read_shard(cache, description, shard, fields='ids')['ids'].tolist()
                    for ids, placeholders in batches(identities):
                        records = db.execute('SELECT id, smiles, checksum FROM structures '
                                             f'WHERE id IN ({placeholders})', ids).fetchall()
                        if len(ids) != len(records):
                            raise ValueError('Missing or duplicate fingerprint IDs in the source library')
                        chemistry = []
                        for identity, smiles, checksum in records:
                            validated_record(source_digest, identity, smiles, checksum)
                            molecule = Chem.MolFromSmiles(smiles.decode())
                            if molecule is None or not molecule.GetNumAtoms():
                                raise ValueError(f'Cached candidate {identity.decode()} has unusable SMILES in the source library')
                            canonical = canonical_structure(molecule).encode()
                            core = scaffold(molecule).encode()
                            chemistry.append((canonical, core, chemistry_hash(checksum, canonical, core), identity))
                        updated = db.executemany('UPDATE structures SET canonical = ?, scaffold = ?, chemistry_checksum = ? '
                                                 'WHERE id = ? AND canonical IS NULL', chemistry).rowcount
                        if updated != len(ids):
                            raise ValueError('Repeated fingerprint ID in the source library')
                        written += updated
                if written != description['rows']:
                    raise ValueError('Fingerprint cache row count disagrees with manifest')
                db.execute('INSERT INTO assay_chemistry VALUES (?)', (signature(description),))
        with path.open('rb+') as snapshot:
            fsync(snapshot.fileno())
        link(path, output)
    return dict(rows=written, source_sha256=source_hash, wall_seconds=perf_counter() - started,
                source_bytes=source_index.stat().st_size, bytes_on_disk=output.stat().st_size)


def lookup(path, metadata, candidates, measured, parse, *, expected_smiles=None):
    """Return canonical and scaffold names for ranked IDs from an extended index."""
    digest = metadata['source_sha256']
    source_digest = bytes.fromhex(digest)
    found = {}
    try:
        with connect_readonly(path) as db:
            db.execute('BEGIN')
            validate_source(db, path, digest)
            table = db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'assay_chemistry' AND type = 'table'").fetchone()
            if table is None:
                return None
            if db.execute('SELECT signature FROM assay_chemistry LIMIT 2').fetchall() != [(signature(metadata),)]:
                raise ValueError('Assay chemistry index differs in library identity or chemistry configuration')
            for ids, placeholders in batches(candidates | measured.keys()):
                rows = db.execute('SELECT id, smiles, checksum, canonical, scaffold, chemistry_checksum '
                                  f'FROM structures WHERE id IN ({placeholders})', ids)
                for identity, smiles, checksum, canonical, core, profile_checksum in rows:
                    validated_record(source_digest, identity, smiles, checksum)
                    if expected_smiles is not None and smiles != expected_smiles.get(identity):
                        return None
                    if canonical is not None:
                        if (not isinstance(canonical, bytes) or not canonical or not isinstance(core, bytes) or not core
                                or profile_checksum != chemistry_hash(checksum, canonical, core)):
                            raise ValueError(f'Invalid assay chemistry record for ID {identity.decode()}')
                        text = canonical.decode()
                    else:
                        if identity in candidates or core is not None or profile_checksum is not None:
                            raise ValueError(f'Missing assay chemistry for ID {identity.decode()}')
                        _, text = parse(smiles.decode())
                    if identity in measured and text != measured[identity]:
                        raise ValueError(f'Measured structure for {identity.decode()} disagrees with the source library')
                    if identity in candidates:
                        found[identity] = text, core.decode()
    except sqlite3.Error as error:
        raise ValueError(f'Cannot read assay chemistry index {path}: {error}') from error
    if candidates - found.keys():
        raise ValueError('A scored candidate ID is missing from the source library')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-index', required=True, type=Path, help='existing read-only SMILES snapshot')
    parser.add_argument('--cache', required=True, type=Path, help='existing fingerprint cache')
    parser.add_argument('--out', required=True, type=Path, help='new extended SQLite snapshot')
    args = parser.parse_args()
    try:
        result = build(args.source_index, args.cache, args.out)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
