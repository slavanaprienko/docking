#!/usr/bin/env python3
"""Dock shared or target-specific shortlists against receptor pockets."""

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import batched
import json
import math
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, SimpleQueue
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import get_ident
from time import perf_counter

if __package__:
    from . import dock_shortlist as docking
    from .source_index import add_source_argument, find_smiles
else:
    import dock_shortlist as docking
    from source_index import add_source_argument, find_smiles


def triple(value, field):
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or
            any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError(f'{field} must contain three finite numbers')
    return value


def load_targets(args):
    manifest = json.loads(args.targets.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError('Provide a nonempty array of receptor targets')
    fields = {'id', 'receptor', 'chain', 'center', 'size'}
    targets, seen = [], set()
    for item in manifest:
        if not isinstance(item, dict) or set(item) - fields:
            raise ValueError('Each target takes id, receptor, center, and optional chain and size')
        identity, receptor = item.get('id'), item.get('receptor')
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError('Target IDs must be unique nonempty strings')
        if not isinstance(receptor, str) or not receptor:
            raise ValueError(f'Missing receptor path for {identity}')
        seen.add(identity)
        target = argparse.Namespace(**vars(args))
        target.receptor = args.targets.parent / receptor
        target.chain = item.get('chain')
        target.size = triple(item.get('size', (20, 20, 20)), 'size')
        target.pose_dir = None
        if not target.receptor.is_file():
            raise ValueError(f'Missing receptor file for {identity}')
        if min(target.size) <= 0:
            raise ValueError(f'Pocket widths must be positive for {identity}')
        if target.chain is not None and (not isinstance(target.chain, str) or not target.chain):
            raise ValueError(f'Invalid chain for {identity}')
        targets.append((identity, target, triple(item.get('center'), 'center')))
    return targets


def read_panel(path, targets):
    """Load each requested shortlist before the one shared source lookup."""
    document = json.loads(path.read_text())
    entries = document.get('targets') if isinstance(document, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('The shortlist panel needs a nonempty targets array')
    checksum = document.get('cache_source_sha256')
    if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
        raise ValueError('The shortlist panel needs a valid cache source SHA-256')
    registry = {}
    for entry in entries:
        identity = entry.get('id') if isinstance(entry, dict) else None
        filename = entry.get('shortlist') if isinstance(entry, dict) else None
        if not isinstance(identity, str) or not identity or identity in registry:
            raise ValueError('The shortlist panel needs unique nonempty target IDs')
        if not isinstance(filename, str) or not filename:
            raise ValueError(f'Missing shortlist path for {identity}')
        registry[identity] = (path.parent / filename, entry)
    ranks, member_ids = {}, {}
    for identity, _, _ in targets:
        if identity not in registry:
            raise ValueError(f'Missing shortlist for target {identity}')
        filename, metadata = registry[identity]
        screened = json.loads(filename.read_text())
        if not isinstance(screened, dict) or not isinstance(ranked := screened.get('top'), list):
            raise ValueError(f'The shortlist for {identity} needs a top array')
        if screened.get('cache_source_sha256') != checksum:
            raise ValueError(f'Shortlist for {identity} uses a different SMILES source')
        if ('references_sha256' in metadata and
                screened.get('references_sha256') != metadata['references_sha256']):
            raise ValueError(f'Shortlist references disagree with the manifest for {identity}')
        if 'returned' in metadata and (type(metadata['returned']) is not int or metadata['returned'] != len(ranked)):
            raise ValueError(f'Shortlist count disagrees with the manifest for {identity}')
        ids = set()
        for row in ranked:
            candidate = row.get('id') if isinstance(row, dict) else None
            if not isinstance(candidate, str) or not candidate or candidate.encode() in ids:
                raise ValueError(f'Shortlist for {identity} requires unique nonempty candidate IDs')
            score = row.get('score')
            if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
                raise ValueError(f'Shortlist for {identity} has an invalid priority score')
            ids.add(candidate.encode())
        ranks[identity], member_ids[identity] = ranked, ids
    return ranks, member_ids, checksum


def load_target_shortlists(args, targets):
    ranked, member_ids, checksum = read_panel(args.shortlist_panel, targets)
    wanted = set().union(*member_ids.values())
    structures = find_smiles(args.source, checksum, wanted, source_index=args.source_index)
    absent = wanted - structures.keys()
    if absent:
        for target, ids in member_ids.items():
            if missing := absent & ids:
                sample = ', '.join(item.decode() for item in sorted(missing)[:3])
                raise ValueError(f'Shortlist for {target} has IDs missing from the SMILES source: {sample}')
    smiles = {identity.decode(): text.decode() for identity, text in structures.items()}
    return ranked, smiles, checksum


def joined_group(group, ranks, smiles):
    """Map each literal SMILES to original target rows and one prepare item."""
    union, routes = {}, defaultdict(list)
    for position, (identity, _, _) in enumerate(group):
        for rank, row in enumerate(ranks[identity], 1):
            text = smiles[row['id']]
            union.setdefault(text, row)
            tie = int.from_bytes(sha256(row['id'].encode()).digest(), 'big')
            routes[text].append((position, rank, row, tie))
    return list(union.values()), routes


def screen_joined(group, ranks, smiles, directory, pool, grid_cache, limit, cache, failures,
                  score_caches=None, *, embedding_iterations=None):
    union, routes = joined_group(group, ranks, smiles)
    if score_caches is None:
        score_caches = [None] * len(group)
    selections = [docking.ScreenSelection(
        docking.native_command(target, center, screening=True, grid_cache=grid_cache), limit, scores)
        for (_, target, center), scores in zip(group, score_caches, strict=True)]
    prepare_wall = 0.0
    for text in (text for text in routes if text in failures):
        for position, rank, row, _ in routes[text]:
            selections[position].select(rank, row, (None, None, failures[text]), 0)
    union = [row for row in union if smiles[row['id']] not in failures]
    with ExitStack() as stage:
        batches = docking.checkpoint_batches(union, smiles, directory, pool, cache,
                                             embedding_iterations=embedding_iterations,
                                             defer_ccd=all(s.worker.cache is not None for s in selections))
        for chunk, prepared, seconds in batches:
            prepare_wall += seconds
            requests = defaultdict(list)
            for (_, row), geometry in zip(chunk, prepared, strict=True):
                text = smiles[row['id']]
                if geometry[2] is not None:
                    failures[text] = geometry[2]
                for position, rank, member, tie in routes[text]:
                    requests[position].append((rank, member, geometry, tie))
            for position, work in requests.items():
                selection = selections[position]
                paths = dict.fromkeys(geometry[0] for _, _, geometry, _ in work if geometry[0] is not None)
                selection.score(stage, paths, list(paths))
                for rank, row, geometry, tie in work:
                    selection.select(rank, row, geometry, tie if geometry[0] is not None else 0)
            for path, _, _ in prepared:
                if path is not None:
                    path.unlink()
    output = []
    for (identity, _, _), selection in zip(group, selections, strict=True):
        selection.results.sort(key=lambda row: row['rank'])
        if len(selection.results) != len(ranks[identity]):
            raise RuntimeError(f'Joined screening did not preserve all candidate rows for {identity}')
        output.append(selection.finish(prepare_wall if ranks[identity] else 0.))
    return output


class _PreparationFuture(Future):
    """The panel caller can prepare more ligands while waiting for this result."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def result(self, timeout=None):
        if timeout is None and get_ident() == self.pool.caller:
            while not self.done() and self.pool.help_once():
                pass
        return super().result(timeout)


class _SharedPreparationPool:
    """One background worker. A second task can run synchronously between native calls."""

    def __init__(self, stack):
        self.caller = get_ident()
        self.pending = SimpleQueue()
        self.started = self.closed = False
        self.background = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        # Cancel queued lookahead first, then join the worker before removing temporary files.
        stack.callback(self.close)

    def submit(self, fn, *args):
        if self.closed or get_ident() != self.caller:
            raise RuntimeError('Expected a submission from the active panel caller')
        if not self.started:
            docking._quiet_warnings()
            self.started = True
        future = _PreparationFuture(self)
        self.pending.put((future, fn, args))
        self.background.submit(self.help_once)
        return future

    def help_once(self):
        try:
            future, fn, args = self.pending.get_nowait()
        except Empty:
            # The caller already handled this submission.
            return False
        if future.set_running_or_notify_cancel():
            try:
                value = fn(*args)
            except BaseException as error:
                future.set_exception(error)
                if get_ident() == self.caller and not isinstance(error, Exception):
                    raise
            else:
                future.set_result(value)
        return True

    def close(self):
        self.closed = True
        while True:
            try:
                future, _, _ = self.pending.get_nowait()
            except Empty:
                return
            future.cancel()


def _sharing_worker(args):
    enabled = getattr(args, 'share_preparation_worker', False)
    if enabled and (args.workers, args.threads) != (2, 1):
        raise ValueError('--share-preparation-worker requires --workers 2 --threads 1')
    return enabled


def _panel_pool(args, count, stack, *, multiprocessing_context=None):
    if _sharing_worker(args):
        return _SharedPreparationPool(stack)
    return docking.preparation_pool(args, count, stack, multiprocessing_context=multiprocessing_context)


def run_panel(args, *, preparation_pool=_panel_pool):
    started = perf_counter()
    embedding_iterations = getattr(args, 'embedding_iterations', None)
    targets = load_targets(args)
    shortlist_panel = getattr(args, 'shortlist_panel', None)
    if shortlist_panel is None:
        ranked, smiles, source_hash = docking.load_candidates(args.shortlist, args.source, source_index=args.source_index)
        requested = preparation_count = len(ranked)
    else:
        ranked, smiles, source_hash = load_target_shortlists(args, targets)
        requested = sum(len(rows) for rows in ranked.values())
        preparation_count = len(set(smiles.values()))
        failed_preparations = {}
    reports = []
    score_directory = getattr(args, 'score_cache', None)
    with TemporaryDirectory(prefix='fixed-dock-panel-') as work, ExitStack() as stack:
        directory = Path(work)
        pool = preparation_pool(args, preparation_count, stack)
        grid_cache = args.grid_cache or directory / 'maps'
        screen_directory = args.screen_cache
        if screen_directory is None and len(targets) > args.sites_at_once:
            screen_directory = directory / 'screen-geometry'
        screen_cache = (docking.PreparationCache(screen_directory, stack, screen=True,
                                                 embedding_iterations=embedding_iterations)
                        if screen_directory else None)
        for group in batched(targets, args.sites_at_once):
            group_start = perf_counter()
            with ExitStack() as screen_stage:
                score_caches = [None] * len(group)
                if score_directory:
                    score_caches = [docking.NativeScoreCache(
                        score_directory, screen_stage,
                        docking.native_command(target, center, screening=True, include_maps=False))
                        for _, target, center in group]
                if shortlist_panel is None:
                    screened = docking.screen_many([(target, center) for _, target, center in group], ranked, smiles,
                                                   directory, pool, grid_cache, args.rescore_top, screen_cache,
                                                   score_caches=score_caches, embedding_iterations=embedding_iterations)
                else:
                    screened = screen_joined(group, ranked, smiles, directory, pool, grid_cache,
                                             args.rescore_top, screen_cache, failed_preparations, score_caches,
                                             embedding_iterations=embedding_iterations)
            screen_seconds = perf_counter() - group_start
            for (identity, target, center), result, screen_scores in zip(group, screened, score_caches, strict=True):
                compounds, checkpoints, peak, prepare_wall, docking_wall, log = result
                with ExitStack() as site:
                    cache = docking.PreparationCache(args.prep_cache or directory / 'relaxed', site,
                                                     embedding_iterations=embedding_iterations)
                    refined_scores = None
                    if checkpoints:
                        if score_directory:
                            scoring = docking.native_command(target, center, include_maps=False)
                            refined_scores = docking.NativeScoreCache(score_directory, site, scoring)
                        prepare, docked, rescore_log = docking.refine_checkpoints(target, center, compounds,
                                                                                checkpoints, smiles, directory,
                                                                                pool, grid_cache, cache,
                                                                                score_cache=refined_scores)
                        prepare_wall += prepare
                        docking_wall += docked
                        log = 'Screen\n' + log + '\nRescore\n' + rescore_log
                    report = docking.cascade_result(target, group_start, source_hash, center, args.rescore_top,
                                                    compounds, checkpoints, peak, prepare_wall, docking_wall,
                                                    log, screen_seconds, cache, None)
                if screen_scores is not None:
                    report['native_score_cache'] = {'screen': screen_scores.statistics()}
                    if refined_scores is not None:
                        report['native_score_cache']['rescore'] = refined_scores.statistics()
                report['timing']['time_to_result_wall'] = perf_counter() - started
                del report['timing']['total_wall']
                report['timing']['group_screen_wall'] = report['rescore'].pop('screen_wall')
                reports.append(dict(id=identity, **report))
    result = dict(source_sha256=source_hash, requested=requested, total_wall=perf_counter() - started,
                  targets=reports)
    if shortlist_panel is not None:
        result.update(unique_source_ids=len(smiles), unique_smiles=preparation_count)
    if screen_cache:
        result['screen_cache'] = screen_cache.statistics()
    return result


def run_shortlist_stream(args, input_stream, output_stream):
    with ExitStack() as resources:
        pools = {}
        if args.grid_cache is None:
            args.grid_cache = Path(resources.enter_context(TemporaryDirectory(prefix='fixed-dock-panel-stream-')))

        def stop_pools():
            while pools:
                _, (_, owner) = pools.popitem()
                owner.close()

        resources.callback(stop_pools)

        @contextmanager
        def request_pool(options, count):
            processes = not _sharing_worker(options) and options.workers > 1 and count > 32
            if processes not in pools:
                owner = ExitStack()
                pool = _panel_pool(options, count, owner, multiprocessing_context=get_context('spawn'))
                pools[processes] = pool, owner
            pool, owner = pools[processes]
            try:
                yield pool
            except BaseException:
                # Finish any in-flight requests before run_panel removes their files.
                del pools[processes]
                owner.close()
                raise

        def preparation_pool(options, count, request):
            return request.enter_context(request_pool(options, count))

        for line in input_stream:
            if not line.strip():
                continue
            identity = None
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError('Each shortlist request must be an object')
                identity = request.get('id')
                if not isinstance(identity, str) or not identity:
                    identity = None
                    raise ValueError('Each shortlist request needs a nonempty string ID')
                if set(request) == {'id', 'shortlist'}:
                    field = 'shortlist'
                elif set(request) == {'id', 'shortlist_panel'}:
                    field = 'shortlist_panel'
                else:
                    raise ValueError('Supply exactly one shortlist or shortlist_panel path per request')
                filename = request[field]
                if not isinstance(filename, str) or not filename:
                    raise ValueError('Each shortlist path must be a nonempty string')
                options = argparse.Namespace(**vars(args))
                setattr(options, field, Path(filename))
                report = run_panel(options, preparation_pool=preparation_pool)
                response = json.dumps({'id': identity, 'result': report}, allow_nan=False)
            except (OSError, RuntimeError, ValueError, OverflowError, sqlite3.Error) as error:
                response = json.dumps({'id': identity, 'error': str(error)})
            print(response, file=output_stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, required=True, help='JSON array of receptor pockets')
    shortlists = parser.add_mutually_exclusive_group(required=True)
    shortlists.add_argument('--shortlist', type=Path, help='One shortlist shared by all targets')
    shortlists.add_argument('--shortlist-panel', type=Path,
                            help='Manifest from fingerprint_screen.py similarity-panel')
    shortlists.add_argument('--shortlist-stream', action='store_true',
                            help='Read shortlist requests and write panel reports as JSON lines')
    add_source_argument(parser)
    parser.add_argument('--fixed-dock', default='fixed-dock')
    parser.add_argument('--rescore-top', type=docking.positive, required=True)
    parser.add_argument('--sites-at-once', type=docking.positive, default=4, help='Maximum simultaneous receptor maps')
    parser.add_argument('--threads', type=docking.positive, default=4, help='Native threads per site')
    parser.add_argument('--workers', type=docking.positive, default=4, help='Shared preparation workers')
    parser.add_argument('--share-preparation-worker', action='store_true',
                        help='Use one background chemistry thread and prepare on the caller between native '
                             'queries. Requires --workers 2 --threads 1.')
    docking.add_embedding_argument(parser)
    parser.add_argument('--starts', type=docking.positive, help='Second-pass native refinement budget')
    parser.add_argument('--staged', action='store_true', help='Use staged native refinement in the second pass')
    parser.add_argument('--diverse-conformers', action='store_true', help='Widen second-pass native shape coverage')
    parser.add_argument('--grid-cache', type=Path)
    parser.add_argument('--screen-cache', type=Path)
    parser.add_argument('--score-cache', type=Path, help='Reuse native score rows across repeated panel runs')
    parser.add_argument('--prep-cache', type=Path)
    args = parser.parse_args()
    try:
        _sharing_worker(args)
    except ValueError as error:
        parser.error(str(error))
    if args.shortlist_stream:
        run_shortlist_stream(args, sys.stdin, sys.stdout)
        return
    try:
        report = run_panel(args)
    except (OSError, RuntimeError, ValueError, OverflowError, sqlite3.Error) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
