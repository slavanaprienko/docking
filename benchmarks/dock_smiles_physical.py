"""Dock a SMILES library with a reusable ligand preparation cache."""

import argparse
from contextlib import ExitStack
import csv
from functools import partial
import json
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter

from dock_shortlist import (BATCH_SIZE, CachedCCD, PreparationCache, add_embedding_argument, finish_preparation,
                            positive, preparation_batches, preparation_pool, prepare, queue_preparation)
from physical_score_cache import PhysicalScoreCache


SCORES = ('key', 'heavy', 'native', 'physical', 'poses')


def requests(source):
    seen = set()
    index = 0
    for line, raw in enumerate(source, 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 2 or fields[1] in seen:
            raise ValueError(f'Expected SMILES and a unique compound ID on line {line}')
        smiles, key = fields
        seen.add(key)
        index += 1
        yield index, {'id': key, 'smiles': smiles}


def geometries(args, source, scratch, pool, cache, score_cache):
    worker = partial(prepare, embedding_iterations=args.embedding_iterations)

    def queue(chunk):
        scores = score_cache.lookup(chunk) if score_cache else {}
        needed = [(index, row) for index, row in chunk if not scores.get(index, ('', ()))[1]]
        smiles = {row['id']: row['smiles'] for _, row in needed}
        jobs = queue_preparation(needed, smiles, scratch, pool, cache, prepare_ligand=worker)
        return needed, smiles, jobs, scores

    def finish(chunk, jobs):
        needed, smiles, jobs, scores = jobs
        prepared = iter(finish_preparation(needed, smiles, scratch, jobs, cache, defer_ccd=True))
        result = []
        for index, _ in chunk:
            token, score = scores.get(index, ('', ()))
            geometry, error = (None, None) if score else next(prepared)
            result.append((geometry, error, token, score))
        return result

    for chunk, prepared, _ in preparation_batches(requests(source), queue, finish):
        for (index, row), values in zip(chunk, prepared, strict=True):
            yield index, row['id'], *values


def native(args, structures, roster, score_file, error_file):
    command = [args.scorer, args.receptor, args.chain, *args.center, '-', str(args.docking_workers)]
    process = None
    mapping = csv.writer(roster, delimiter='\t', lineterminator='\n')
    try:
        for index, key, geometry, error, token, score in structures:
            if geometry is None and not (error or score):
                raise RuntimeError(f'Preparation returned no status for {key}')
            mapping.writerow((index, key, error or '', token, *score))
            if geometry is None:
                continue
            if process is None:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=score_file, stderr=error_file)
            if isinstance(geometry, CachedCCD):
                process.stdin.write(f'data_candidate_{index}\n'.encode())
                process.stdin.write(geometry.body)
            else:
                with geometry.open('rb') as src:
                    copyfileobj(src, process.stdin)
                geometry.unlink()
            process.stdin.write(b'\n')
        if process is None:
            return dict(ligands=0, passed=0)
        process.stdin.close()
        status = process.wait()
        error_file.seek(0)
        log = error_file.read().strip()
        try:
            report = json.loads(log)
            if status not in (0, 1) or not isinstance(report, dict) or 'ligands' not in report or 'passed' not in report:
                raise ValueError
        except ValueError as error:
            raise RuntimeError(f'Physical scorer failed with status {status}\n{log}') from error
        return report
    except BrokenPipeError as error:
        if process is not None:
            process.wait()
        error_file.seek(0)
        raise RuntimeError(f'Physical scorer closed input\n{error_file.read().strip()}') from error
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            if not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass


def combine(roster, native_scores, target, native_report, score_cache):
    roster.seek(0)
    native_scores.seek(0)
    rows = csv.reader(native_scores, delimiter='\t')
    if native_report['ligands'] and tuple(next(rows, ())) != SCORES:
        raise RuntimeError('Physical scorer returned an unexpected header')
    out = csv.writer(target, delimiter='\t', lineterminator='\n')
    out.writerow(SCORES)
    requested = prepared = failures = scored = cached = 0
    for index, identity, error, token, *score in csv.reader(roster, delimiter='\t'):
        requested += 1
        if score:
            out.writerow((identity, *score))
            cached += 1
            continue
        if error:
            out.writerow((identity, 0, 'NA', 'NA', 0))
            failures += 1
            continue
        row = next(rows, ())
        if len(row) != len(SCORES) or row[0] != f'candidate_{index}':
            raise RuntimeError(f'Physical scorer lost the row for {identity}')
        out.writerow((identity, *row[1:]))
        prepared += 1
        if int(row[-1]) > 0:
            scored += 1
            if score_cache:
                score_cache.save(token, row[1:])
    if not requested:
        raise ValueError('The SMILES library is empty')
    if prepared != native_report['ligands'] or scored != native_report['passed'] or next(rows, None) is not None:
        raise RuntimeError('Physical scorer counts differ from the preparation roster')
    return dict(requested=requested, prepared=prepared + cached, preparation_failed=failures, scored=scored + cached)


def screen(args):
    start = perf_counter()
    if not args.receptor.is_file():
        raise ValueError(f'Receptor file is unavailable {args.receptor}')
    with ExitStack() as stack:
        f = stack.enter_context(args.library.open()) if args.library != Path('-') else sys.stdin
        scratch = Path(stack.enter_context(TemporaryDirectory(prefix='fixed-dock-smiles-')))
        cache = PreparationCache(args.cache, stack, embedding_iterations=args.embedding_iterations)
        score_cache = PhysicalScoreCache(args.cache, stack, args, cache) if args.cache_scores else None
        pool = preparation_pool(args, BATCH_SIZE, stack)
        roster, scores, log, joined = [stack.enter_context(TemporaryFile(mode='w+t', newline='')) for _ in range(4)]
        report = native(args, geometries(args, f, scratch, pool, cache, score_cache), roster, scores, log)
        if score_cache:
            with score_cache.db:
                score_cache.check_inputs()
                counts = combine(roster, scores, joined, report, score_cache)
                score_cache.check_inputs()
            counts['score_cache'] = dict(hits=score_cache.hits, stored=score_cache.stored, invalid=score_cache.invalid)
        else:
            counts = combine(roster, scores, joined, report, None)
        joined.seek(0)
        copyfileobj(joined, sys.stdout)
        return dict(**counts, native=report, cache=cache.statistics(), wall=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receptor', type=Path)
    parser.add_argument('chain', help='mmCIF label chain, or an empty string for all chains')
    parser.add_argument('center', nargs=3)
    parser.add_argument('library', type=Path, help="whitespace-delimited SMILES then compound ID, or '-' for stdin")
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--cache-scores', action='store_true', help='also reuse scores for the exact receptor and settings')
    parser.add_argument('--workers', type=positive, default=2, help='ligand preparation workers')
    parser.add_argument('--docking-workers', type=positive, default=2)
    parser.add_argument('--scorer', type=Path, default=Path.home()/'.local/bin/fixed-dock-screen-physical')
    add_embedding_argument(parser)
    args = parser.parse_args()
    try:
        info = screen(args)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(info), file=sys.stderr)
    return int(info['requested'] != info['scored'])


if __name__ == '__main__':
    raise SystemExit(main())
