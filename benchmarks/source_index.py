#!/usr/bin/env python3
"""Build a reusable, read-only SMILES lookup snapshot from a library file."""

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import islice
import json
from os import fsync, link
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter


FORMAT = 0x46445331  # FDS1


def add_source_argument(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--source', type=Path, help='SMILES and ID file used for the fingerprint cache')
    source.add_argument('--source-index', type=Path, help='Read-only snapshot of that SMILES library')


def _record_hash(source_digest, identity, smiles):
    return sha256(source_digest + len(identity).to_bytes(8, 'little') + identity + smiles).digest()[:16]


def build(source, output):
    start = perf_counter()
    if output.exists():
        raise FileExistsError(output)
    parsed = skipped = 0
    digest = sha256()
    with TemporaryDirectory(prefix='.source-index-', dir=output.parent) as directory:
        temporary = Path(directory) / 'build'
        compacted = Path(directory) / 'snapshot'
        with source.open('rb') as stream, closing(sqlite3.connect(temporary)) as db, db:
            source_digest = file_digest(stream, 'sha256').digest()
            stream.seek(0)
            db.execute(f'PRAGMA application_id = {FORMAT}')
            db.execute('CREATE TABLE metadata (source_sha256 TEXT NOT NULL)')
            db.execute('CREATE TABLE structures (id BLOB PRIMARY KEY, smiles BLOB, checksum BLOB) WITHOUT ROWID')
            while lines := list(islice(stream, 4096)):
                digest.update(b''.join(lines))
                records = []
                for line in lines:
                    fields = line.split()
                    if len(fields) != 2:
                        skipped += 1
                        continue
                    smiles, identity = fields
                    records.append((identity, smiles, _record_hash(source_digest, identity, smiles)))
                parsed += len(records)
                # Mark conflicting IDs without discarding the rest of the source.
                db.executemany('INSERT INTO structures VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE '
                               'SET smiles = NULL, checksum = NULL WHERE structures.smiles <> excluded.smiles',
                               records)
            if digest.digest() != source_digest:
                raise ValueError(f'{source} changed while building the SMILES snapshot')
            source_hash = source_digest.hex()
            db.execute('INSERT INTO metadata VALUES (?)', (source_hash,))
            identities = db.execute('SELECT COUNT(*) FROM structures').fetchone()[0]
            db.commit()
            # Repack the completed B-tree so incremental inserts leave no sparse pages.
            db.execute('VACUUM INTO ?', (str(compacted),))
        with compacted.open('rb+') as snapshot:
            fsync(snapshot.fileno())
        # A concurrent reader sees either a committed snapshot or no file.
        # An existing destination wins even if another builder published first.
        link(compacted, output)
    return dict(source_sha256=source_hash, parsed_rows=parsed, ignored_lines=skipped,
                unique_ids=identities, bytes_on_disk=output.stat().st_size, wall_seconds=perf_counter() - start)


def _ambiguous(identity):
    return ValueError(f'ID {identity.decode()} refers to different SMILES in the library')


def _lookup_raw(source, expected_hash, requested):
    digest = sha256()
    found = {}
    with source.open('rb') as stream:
        while lines := list(islice(stream, 4096)):
            digest.update(b''.join(lines))
            for line in lines:
                fields = line.split()
                if len(fields) != 2 or fields[1] not in requested:
                    continue
                smiles, identity = fields
                if found.setdefault(identity, smiles) != smiles:
                    raise _ambiguous(identity)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f'{source} differs from the source used to build the fingerprint cache')
    return found


def _lookup_index(path, expected_hash, requested):
    found = {}
    location = path.resolve().as_uri() + '?mode=ro'
    try:
        with closing(sqlite3.connect(location, uri=True)) as db:
            db.execute('PRAGMA trusted_schema = OFF')
            if db.execute('PRAGMA application_id').fetchone() != (FORMAT,):
                raise ValueError(f'Unsupported SMILES snapshot format in {path}')
            db.execute('BEGIN')
            source = db.execute('SELECT source_sha256 FROM metadata LIMIT 2').fetchall()
            if source != [(expected_hash,)]:
                raise ValueError(f'{path} differs from the source used to build the fingerprint cache')
            source_digest = bytes.fromhex(expected_hash)
            # Sorted IDs group page lookups. The shortlist itself retains its order.
            ids = iter(sorted(requested))
            while batch := list(islice(ids, 512)):
                placeholders = ','.join('?' for _ in batch)
                for identity, smiles, checksum in db.execute(
                        f'SELECT id, smiles, checksum FROM structures WHERE id IN ({placeholders})', batch):
                    if smiles is None and checksum is None:
                        raise _ambiguous(identity)
                    if not isinstance(smiles, bytes) or checksum != _record_hash(source_digest, identity, smiles):
                        raise ValueError(f'Invalid SMILES snapshot record for ID {identity.decode()}')
                    found[identity] = smiles
    except sqlite3.Error as error:
        raise ValueError(f'Cannot read SMILES snapshot {path}: {error}') from error
    return found


def find_smiles(source, expected_hash, requested, *, source_index=None):
    """Fetch exact SMILES bytes for the requested IDs found in the given source."""
    if (source is None) == (source_index is None):
        raise ValueError('Specify exactly one SMILES source or snapshot')
    if source_index is not None:
        return _lookup_index(source_index, expected_hash, requested)
    return _lookup_raw(source, expected_hash, requested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.source, args.output), indent=2, allow_nan=False))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
