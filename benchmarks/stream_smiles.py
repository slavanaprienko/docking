"""Screen a one-pass SMILES stream with a bounded preparation working set."""

import argparse
from contextlib import ExitStack, closing
from functools import partial
import json
from pathlib import Path
from shutil import copyfileobj
import sqlite3
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter

from dock_shortlist import (BATCH_SIZE, PreparationCache, add_embedding_argument, finish_preparation,
                            positive, preparation_batches, preparation_pool, prepare, queue_preparation)
from dock_smiles_physical import combine, native


class ReadCache(PreparationCache):
    """Validate existing geometry using a read-only database connection."""

    def __init__(self, source, scratch, stack, *, embedding_iterations):
        filename = source/'prepared-v1.sqlite3'
        if not filename.is_file():
            raise ValueError(f'Prepared geometry cache is unavailable at {filename}')
        with ExitStack() as identity:
            super().__init__(scratch/'identity', identity, embedding_iterations=embedding_iterations)
        uri = filename.resolve().as_uri()+'?mode=ro'
        self.db = stack.enter_context(closing(sqlite3.connect(uri, uri=True, timeout=30)))
        self.has_failure_table = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embedding_failures'"
        ).fetchone() is not None

    def save(self, records, *, failures=None):
        pass


class UniqueIDs:
    """Store exact large-stream identifiers on disk once the memory cap is reached."""

    def __init__(self, scratch, stack, limit=65536):
        self.scratch = scratch
        self.stack = stack
        self.limit = limit
        self.memory = set()
        self.db = None

    def add(self, key):
        if self.db is None:
            if key in self.memory:
                return False
            if len(self.memory) < self.limit:
                self.memory.add(key)
                return True
            self.db = self.stack.enter_context(closing(sqlite3.connect(self.scratch/'ids.sqlite3')))
            # This database is request-local and discarded after input validation.
            self.db.execute('PRAGMA journal_mode=OFF')
            self.db.execute('PRAGMA cache_size=-2048')
            self.db.execute('CREATE TABLE ids (value TEXT PRIMARY KEY) WITHOUT ROWID')
            self.db.executemany('INSERT INTO ids VALUES (?)', ((value,) for value in self.memory))
            self.memory = None
        return self.db.execute('INSERT OR IGNORE INTO ids VALUES (?)', (key,)).rowcount == 1


def requests(source, unique):
    index = 0
    for line, raw in enumerate(source, 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 2 or not unique.add(fields[1]):
            raise ValueError(f'Expected SMILES and a unique compound ID on line {line}')
        smiles, key = fields
        index += 1
        yield index, {'id': key, 'smiles': smiles}


def geometries(args, source, ids, scratch, pool, cache):
    worker = partial(prepare, embedding_iterations=args.embedding_iterations)

    def queue(chunk):
        smiles = {row['id']: row['smiles'] for _, row in chunk}
        return smiles, queue_preparation(chunk, smiles, scratch, pool, cache, prepare_ligand=worker)

    def finish(chunk, jobs):
        smiles, submitted = jobs
        return finish_preparation(chunk, smiles, scratch, submitted, cache, defer_ccd=True)

    for chunk, prepared, _ in preparation_batches(requests(source, ids), queue, finish):
        for (index, row), (geometry, error) in zip(chunk, prepared, strict=True):
            yield index, row['id'], geometry, error, '', ()


def screen(args):
    begin = perf_counter()
    if not args.receptor.is_file():
        raise ValueError(f'Receptor file is unavailable {args.receptor}')
    with ExitStack() as stack:
        source = sys.stdin if args.library == Path('-') else stack.enter_context(args.library.open())
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix='fixed-dock-stream-')))
        ids = UniqueIDs(scratch, stack)
        cache = (ReadCache(args.read_cache,scratch,stack,embedding_iterations=args.embedding_iterations)
                 if args.read_cache is not None else None)
        pool = preparation_pool(args, BATCH_SIZE, stack)
        roster, scores, log, joined = [stack.enter_context(TemporaryFile(mode='w+t',newline='',dir=scratch))
                                       for _ in range(4)]
        report = native(args, geometries(args,source,ids,scratch,pool,cache), roster, scores, log)
        result = combine(roster, scores, joined, report, None)
        joined.seek(0)
        copyfileobj(joined,sys.stdout)
        return dict(**result,native=report,cache=cache.statistics() if cache else None,
                    spilled_ids=ids.db is not None, wall=perf_counter()-begin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receptor', type=Path)
    parser.add_argument('chain', help='mmCIF label chain, or an empty string for all chains')
    parser.add_argument('center', nargs=3)
    parser.add_argument('library', type=Path, help="whitespace-delimited SMILES then compound ID, or '-' for stdin")
    parser.add_argument('--read-cache', type=Path, help='reuse verified geometry without persisting new entries')
    parser.add_argument('--workers', type=positive, default=2, help='ligand preparation workers')
    parser.add_argument('--docking-workers', type=positive, default=2)
    parser.add_argument('--scorer', type=Path, default=Path.home()/'.local/bin/fixed-dock-screen-physical')
    add_embedding_argument(parser)
    args = parser.parse_args()
    try:
        info = screen(args)
    except (ValueError,RuntimeError,OSError,sqlite3.Error) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(info), file=sys.stderr)
    return int(info['requested'] != info['scored'])


if __name__=='__main__':
    raise SystemExit(main())
