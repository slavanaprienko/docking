#!/usr/bin/env python3
"""Generate conformers only for a screened shortlist and dock them on one worker."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, closing
import csv
from functools import partial
from hashlib import sha256
import heapq
from importlib import import_module
from importlib.util import find_spec
from itertools import batched
import json
import math
from pathlib import Path
import platform
import sqlite3
from shutil import copyfile, copyfileobj
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
import zlib

import gemmi
from rdkit import rdBase

if __package__:
    from .native_score_cache import CachedCCD, NativeScoreCache
    from .source_index import add_source_argument, find_smiles
else:
    from native_score_cache import CachedCCD, NativeScoreCache
    from source_index import add_source_argument, find_smiles

_PREPARATION = f'{__package__}.ligand_preparation' if __package__ else 'ligand_preparation'
SCREEN_STARTS = 48
BATCH_SIZE = 128
COMPRESSED_GEOMETRY = b'\x01'
POSE_STREAM_HELP = b'Stream poses and counts with --ligand-list, --scores-out - and --out-dir.'
# The preparation workers return public error strings. These exact messages
# originate in the seeded embedding recipe before a geometry is produced.
EMBEDDING_FAILURES = frozenset({
    'Expected a connected, parseable molecule with two or more heavy atoms',
    'The ligand contains a radical',
    'The ligand contains an unsupported bond type',
    'ETKDG failed to generate a conformer',
    'Generated coordinates disagree with specified stereochemistry',
})
MAX_EMBEDDING_FAILURE_LENGTH = max(map(len, EMBEDDING_FAILURES))


def __getattr__(name):
    if name == 'ligand_preparation':
        return import_module(_PREPARATION)
    raise AttributeError(name)


# Cached runs need the exact recipe bytes but no geometry code. Keep
# these callables at module scope so spawned workers can import them.
def prepare(task, *, embed_only=False, embedding_iterations=None):
    return import_module(_PREPARATION).prepare(task, embed_only=embed_only, embedding_iterations=embedding_iterations)


def _prepare_checkpoint(task, embedding_iterations=None):
    return import_module(_PREPARATION).prepare_checkpoint(task, embedding_iterations)


def _relax_checkpoint(task):
    return import_module(_PREPARATION).relax_checkpoint(task)


def _quiet_warnings():
    import_module(_PREPARATION).quiet_warnings()


def read_shortlist(shortlist):
    screened = json.loads(shortlist.read_text())
    if not isinstance(screened, dict) or not isinstance(rows := screened.get('top'), list):
        raise ValueError('The shortlist needs a top array of candidates')
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError('Each screened candidate must be an object')
    identifiers = [row.get('id') for row in rows]
    if any(not isinstance(identity, str) or not identity for identity in identifiers):
        raise ValueError('Each screened candidate needs a nonempty string ID')
    ids = {identity.encode() for identity in identifiers}
    if len(ids) != len(rows):
        raise ValueError('Shortlist IDs must be unique')
    source_hash = screened.get('cache_source_sha256')
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in '0123456789abcdef' for c in source_hash):
        raise ValueError('The shortlist needs a valid cache source SHA-256')
    return rows, ids, source_hash


def load_candidates(shortlist, source, *, source_index=None):
    rows, ids, source_hash = read_shortlist(shortlist)
    structures = find_smiles(source, source_hash, ids, source_index=source_index)
    if ids - structures.keys():
        raise ValueError('A screened ID is missing from the source library')
    return rows, {identity.decode(): smiles.decode() for identity, smiles in structures.items()}, source_hash


def pocket_center(args):
    if args.center is not None:
        return args.center
    if args.predicted_pockets is not None:
        with args.predicted_pockets.open(newline='') as stream:
            rows = csv.DictReader(stream, skipinitialspace=True)
            for row in rows:
                values = {key.strip(): value for key, value in row.items()}
                if int(values['rank']) == args.pocket_rank:
                    center = [float(values[f'center_{axis}']) for axis in 'xyz']
                    if all(map(math.isfinite, center)):
                        return center
        raise ValueError(f'No finite center with rank {args.pocket_rank} in {args.predicted_pockets}')

    document = gemmi.cif.read(str(args.receptor))
    rows = document.sole_block().find('_atom_site.', (
        'group_PDB', 'label_asym_id', 'label_seq_id', 'label_atom_id', 'type_symbol',
        'Cartn_x', 'Cartn_y', 'Cartn_z', 'pdbx_PDB_model_num', 'occupancy',
        'label_comp_id', 'auth_seq_id',
    ))
    if not len(rows):
        raise ValueError(f'{args.receptor} has no complete PDB mmCIF atom loop')
    first_model = rows[0].str(8)
    sites = {}
    components = set()
    residues = set(args.site_residues or ())
    for row in rows:
        if row.str(8) != first_model:
            continue
        if args.cocrystal_instance:
            if (row.str(0) != 'HETATM' or row.str(1) != args.cocrystal_instance
                    or row.str(4).upper() in {'H', 'D'} or row.str(10) in {'HOH', 'DOD'}):
                continue
            components.add((row.str(10), row.str(11)))
            key = row.str(3)
        else:
            if (row.str(0) != 'ATOM' or row.str(1) != args.chain or row.str(3) != 'CA'
                    or row.str(2) not in residues):
                continue
            key = row.str(2)
        xyz = tuple(gemmi.cif.as_number(row[i]) for i in range(5, 8))
        occupancy = gemmi.cif.as_number(row[9], 1.0)
        if all(map(math.isfinite, xyz)) and occupancy > sites.get(key, (0.0, ()))[0]:
            sites[key] = occupancy, xyz
    if args.cocrystal_instance and len(components) != 1:
        raise ValueError('The co-crystal label chain must identify exactly one ligand residue')
    if not sites or (residues and sites.keys() != residues):
        raise ValueError('The selected mmCIF pocket atoms or Cα residues are missing')
    return [math.fsum(site[1][axis] for site in sites.values()) / len(sites) for axis in range(3)]


def preparation_source(embedding_iterations=None):
    spec = find_spec(_PREPARATION)
    if spec is None or spec.origin is None:
        raise ImportError(f'Cannot locate {_PREPARATION}')
    source = Path(spec.origin).read_bytes()
    if embedding_iterations is None:
        # The uncapped branch runs the previous recipe. Keep its cache identity
        # only when all other source bytes still match the verified revision.
        previous = (source.replace(b', embedding_iterations=None', b'')
                    .replace(b', embedding_iterations)', b')')
                    .replace(b'    if embedding_iterations is not None:\n'
                             b'        etkdg.maxIterations = embedding_iterations\n', b'', 1))
        if sha256(previous).hexdigest() == '084a3caf16e1a3744abd6b342d0eb78225a39894301534a40006214215dd75a6':
            return previous
    return source


class PreparationCache:
    """Persist prepared inputs and deterministic embedding failures."""

    def __init__(self, directory, stack, *, embed_only=False, screen=False, embedding_iterations=None):
        directory.mkdir(parents=True, exist_ok=True)
        filename = 'screen-v1.sqlite3' if screen else 'prepared-v1.sqlite3'
        self.db = stack.enter_context(closing(sqlite3.connect(directory / filename, timeout=30)))
        schema = ('CREATE TABLE IF NOT EXISTS prepared (key BLOB NOT NULL PRIMARY KEY, '
                  'body BLOB NOT NULL, checksum BLOB NOT NULL)')
        # Row-ID tables can keep larger geometry payloads on their ordinary data pages.
        self.db.execute(schema if screen else schema + ' WITHOUT ROWID')
        self.has_failure_table = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embedding_failures'"
        ).fetchone() is not None
        # An unrelated wrapper or docking option change can reuse prepared inputs.
        versions = (rdBase.rdkitVersion, rdBase.rdkitBuild, gemmi.__version__,
                    platform.python_version(), platform.system(), platform.machine(), embed_only)
        if embedding_iterations is not None:
            versions += (embedding_iterations,)
        recipe = preparation_source(embedding_iterations)
        # This coordinate access change preserves every serialized value.
        # Reuse the old cache identity only for that exact recipe revision.
        previous_recipe = recipe.replace(
            b'        point = coordinates.GetAtomPosition(i)\n        position = (point.x, point.y, point.z)\n',
            b'        position = tuple(coordinates.GetAtomPosition(i))\n', 1)
        if sha256(previous_recipe).hexdigest() == '804bc3b5115dda0b8fb7216a4860e8c85c3a25607f17c291fd6869d6c83cd544':
            recipe = previous_recipe
        self.prefix = sha256(recipe + json.dumps(versions).encode()).digest()
        self.hits = self.misses = self.stored = self.invalid = 0
        self.failure_hits = self.failure_stored = self.failure_invalid = 0

    def key(self, smiles):
        # Canonically equivalent SMILES can have different input atom orders.
        return sha256(self.prefix + smiles.encode()).digest()

    def get(self, smiles, *, decode=None):
        key = self.key(smiles)
        row = self.db.execute('SELECT body, checksum FROM prepared WHERE key=?', (key,)).fetchone()
        if row is not None:
            body, checksum = row
            if isinstance(body, bytes) and body and sha256(key + body).digest() == checksum:
                value = body if decode is None else decode(body)
                if value is not None:
                    self.hits += 1
                    return value
            self.invalid += 1
        self.misses += 1
        return None

    def get_failure(self, smiles):
        if not self.has_failure_table:
            return None
        key = self.key(smiles)
        row = self.db.execute("SELECT CASE WHEN typeof(message)='blob' AND length(message)<=? THEN message END, "
                              "CASE WHEN typeof(checksum)='blob' AND length(checksum)=32 THEN checksum END "
                              'FROM embedding_failures WHERE key=?', (MAX_EMBEDDING_FAILURE_LENGTH, key)).fetchone()
        if row is not None:
            message, checksum = row
            if message is not None and message.isascii():
                error = message.decode('ascii')
                if error in EMBEDDING_FAILURES and sha256(key + b'embed\0' + message).digest() == checksum:
                    self.failure_hits += 1
                    return error
            self.failure_invalid += 1
        return None

    def save(self, records, *, failures=None):
        failure_records = []
        for smiles, error in (failures or {}).items():
            if error in EMBEDDING_FAILURES:
                key = self.key(smiles)
                message = error.encode('ascii')
                failure_records.append((key, message, sha256(key + b'embed\0' + message).digest()))
        if records or failure_records:
            with self.db:
                if records:
                    self.db.executemany('INSERT OR REPLACE INTO prepared VALUES (?, ?, ?)', records)
                if failure_records:
                    if not self.has_failure_table:
                        self.db.execute('CREATE TABLE IF NOT EXISTS embedding_failures (key BLOB NOT NULL PRIMARY KEY, '
                                        'message BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID')
                    self.db.executemany('INSERT OR REPLACE INTO embedding_failures VALUES (?, ?, ?)', failure_records)
            self.stored += len(records)
            self.failure_stored += len(failure_records)
            self.has_failure_table |= bool(failure_records)

    def statistics(self):
        stats = dict(hits=self.hits, misses=self.misses, stored=self.stored, invalid=self.invalid)
        if self.failure_hits or self.failure_stored or self.failure_invalid:
            stats['embedding_failures'] = dict(hits=self.failure_hits, stored=self.failure_stored,
                                               invalid=self.failure_invalid)
        return stats


def ligand_body(path, header):
    raw = path.read_bytes()
    if not raw.startswith(header):
        raise ValueError('Unexpected ligand CCD block header')
    return raw[len(header):]


def queue_preparation(chunk, smiles, directory, pool, cache, prepare_ligand=prepare, *, checkpoints=None):
    jobs = {}
    for index, entry in chunk:
        text = smiles[entry['id']]
        if text not in jobs:
            cached = cache.get(text) if cache else None
            error = cache.get_failure(text) if cache and cached is None and checkpoints is None else None
            geometry_input = text if checkpoints is None else checkpoints[index]
            future = (pool.submit(prepare_ligand, (index, geometry_input, directory))
                      if cached is None and error is None else None)
            jobs[text] = future, cached, error
    return jobs


def restore_ccd(directory, index, body, defer):
    ligand = CachedCCD(directory / f'candidate_{index}.cif', body)
    return ligand if defer else ligand.materialize()


def finish_preparation(chunk, smiles, directory, jobs, cache, *, cache_failures=True, defer_ccd=False):
    prepared, records, failures = [], [], {}
    for index, entry in chunk:
        text = smiles[entry['id']]
        future, body, error = jobs[text]
        if body is not None:
            path = restore_ccd(directory, index, body, defer_ccd)
            error = None
        elif future is not None:
            path, error = future.result()
            if path is not None and (cache or len(jobs) < len(chunk)):
                body = ligand_body(path, f'data_candidate_{index}\n'.encode())
                jobs[text] = None, body, None
                if cache:
                    key = cache.key(text)
                    records.append((key, body, sha256(key + body).digest()))
            elif path is None and cache and cache_failures and error in EMBEDDING_FAILURES:
                failures[text] = error
                jobs[text] = None, None, error
        else:
            path = None
        prepared.append((path, error))
    if cache:
        cache.save(records, failures=failures)
    return prepared


def preparation_batches(items, queue, finish):
    """Keep one batch preparing while the current batch is docked."""
    chunks = iter(batched(items, BATCH_SIZE))
    if not (chunk := next(chunks, None)):
        return
    started = perf_counter()
    jobs = queue(chunk)
    for following in chunks:
        queued = queue(following)
        prepared = finish(chunk, jobs=jobs)
        yield chunk, prepared, perf_counter() - started
        started = perf_counter()
        chunk, jobs = following, queued
    prepared = finish(chunk, jobs=jobs)
    yield chunk, prepared, perf_counter() - started


def preparation_pool(args, count, stack, *, multiprocessing_context=None):
    if count <= 32 or args.workers == 1:
        return stack.enter_context(ThreadPoolExecutor(max_workers=args.workers, initializer=_quiet_warnings))
    return stack.enter_context(ProcessPoolExecutor(max_workers=args.workers,
                                                   initializer=_quiet_warnings,
                                                   mp_context=multiprocessing_context))


def native_command(args, center, *, screening=False, grid_cache=None, include_maps=True):
    command = [args.fixed_dock, '--receptor', str(args.receptor), '--center', *map(str, center),
               '--size', *map(str, args.size), '--threads', str(args.threads)]
    if args.chain:
        command.extend(('--chain', args.chain))
    starts = SCREEN_STARTS if screening else getattr(args, 'starts', None)
    if starts is not None:
        command.extend(('--starts', str(starts)))
    if include_maps:
        if grid_cache is None:
            grid_cache = getattr(args, 'grid_cache', None)
        if grid_cache is not None:
            command.extend(('--grid-cache', str(grid_cache)))
    if not screening and getattr(args, 'diverse_conformers', False):
        command.append('--diverse-conformers')
    if not screening and args.staged:
        command.append('--staged')
    return command


class DockWorker:
    columns = ('index', 'ligand', 'heavy_atoms', 'score')

    def __init__(self, command):
        self.command = [*command, '--ligand-list', '-', '--scores-out', '-']
        self.diagnostic = ''
        self.count = 0

    def __enter__(self):
        self.log = TemporaryFile(mode='w+t')
        try:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True)
        except OSError:
            self.log.close()
            raise
        self.reader = ThreadPoolExecutor(max_workers=1)
        if tuple(self.process.stdout.readline().rstrip('\n').split('\t')) != self.columns:
            self.__exit__(RuntimeError, None, None)
            raise RuntimeError(f'Native scoring worker failed to start: {self.diagnostic.strip()}')
        return self

    def query(self, paths):
        def read_scores():
            return [tuple(self.process.stdout.readline().rstrip('\n').split('\t')) for _ in paths]

        pending = self.reader.submit(read_scores)
        self.process.stdin.write(''.join(f'{path}\n' for path in paths) + '\n')
        self.process.stdin.flush()
        rows = pending.result()
        for offset, (row, path) in enumerate(zip(rows, paths, strict=True), 1):
            if (len(row) != len(self.columns) or row[0] != str(self.count + offset)
                    or row[1] != path.stem):
                raise RuntimeError(f'Native scoring worker returned an invalid row for {path.stem}')
        self.count += len(rows)
        return [self.decode(row) for row in rows]

    def decode(self, row):
        return int(row[2]), None if row[3] == 'NA' else float(row[3])

    def __exit__(self, error, *_):
        if error and self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            code = self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
        self.reader.shutdown()
        self.process.stdout.close()
        self.log.seek(0)
        self.diagnostic = self.log.read()
        self.log.close()
        if error is None and (code not in (0, 1) or 'Processed ligands' not in self.diagnostic):
            raise RuntimeError(f'Native scoring worker failed: {self.diagnostic.strip()}')


class PoseDockWorker(DockWorker):
    columns = (*DockWorker.columns, 'poses')

    def __init__(self, command, directory, modes):
        super().__init__([*command, '--out-dir', str(directory), '--modes', str(modes)])
        self.modes = modes

    def decode(self, row):
        heavy, score = super().decode(row)
        count = int(row[4])
        if (heavy <= 0 or not 0 <= count <= self.modes or (score is None) != (count == 0)
                or (score is not None and not math.isfinite(score))):
            raise RuntimeError(f'Native pose worker returned an invalid summary for {row[1]}')
        return heavy, score, count


class ScoreWorker:
    def __init__(self, command, cache=None):
        self.command = command
        self.cache = cache
        self.worker = None

    def query(self, stage, paths):
        def evaluate(uncached):
            if self.worker is None:
                self.worker = stage.enter_context(DockWorker(self.command))
            return self.worker.query(uncached)

        return self.cache.query(paths, evaluate) if self.cache is not None else evaluate(paths)

    @property
    def diagnostic(self):
        return self.worker.diagnostic if self.worker is not None else ''


def has_pose_stream(binary):
    result = subprocess.run([binary, '--help'], capture_output=True)
    return result.returncode == 0 and POSE_STREAM_HELP in result.stdout


def publish_pose(args, row, component, pose):
    prepared = args.pose_dir / f'shortlist-{row["rank"]:06d}-component.cif'
    copyfile(component, prepared)
    row['prepared_file'] = str(prepared)
    if pose is not None:
        output = args.pose_dir / f'shortlist-{row["rank"]:06d}-poses.cif'
        copyfile(pose, output)
        row['pose_file'] = str(output)


def write_shortlist_poses(args, command, directory, entries):
    library = directory / 'shortlist.cif'
    with library.open('wb') as stream:
        for _, path in entries:
            with path.open('rb') as source:
                copyfileobj(source, stream)
            stream.write(b'\n')
    staging = directory / 'poses'
    mode = ['--ligand-batch', str(library), '--out-dir', str(staging), '--modes', str(args.modes)]
    process = subprocess.run([*command, *mode], capture_output=True, text=True)
    if process.returncode not in (0, 1) or 'Grid seconds' not in process.stdout:
        raise RuntimeError(f'Pose worker failed: {process.stderr.strip()}')
    args.pose_dir.mkdir(parents=True, exist_ok=False)
    for ordinal, (row, component) in enumerate(entries, 1):
        atom_types = gemmi.cif.read_file(str(component)).sole_block().find_values('_chem_comp_atom.type_symbol')
        row['heavy_atoms'] = sum(element.upper() not in {'H', 'D'} for element in atom_types)
        path = staging / f'ligand-{ordinal}-poses.cif'
        if path.is_file():
            scores = gemmi.cif.read_file(str(path)).sole_block().find_values('_fixed_dock_pose.score')
            row.update(status='docked', score=float(scores[0]), poses=len(scores))
            publish_pose(args, row, component, path)
        else:
            publish_pose(args, row, component, None)
    native_lines = process.stdout.splitlines()
    grid_time = next(line for line in native_lines if line.startswith('Grid seconds '))
    cache_lines = [line for line in native_lines if line.startswith('Grid cache loaded maps ')]
    return '\n'.join((grid_time, *cache_lines, f'Processed ligands {len(entries)}', process.stderr))


class PoseOutput:
    def __init__(self, args, command, directory):
        self.args = args
        self.command = command
        self.directory = directory
        self.staging = directory / 'streamed-poses'
        self.worker = None
        self.streaming = None
        self.entries = []

    def add(self, stage, prepared):
        if not prepared:
            return
        if self.streaming is None:
            self.streaming = has_pose_stream(self.command[0])
        if not self.streaming:
            self.entries.extend(prepared)
            return
        if self.worker is None:
            self.worker = stage.enter_context(PoseDockWorker(self.command, self.staging, self.args.modes))
        offset = self.worker.count
        scores = self.worker.query([path for _, path in prepared])
        for i, ((row, component), (heavy, score, count)) in enumerate(zip(prepared, scores, strict=True), 1):
            path = self.staging / f'ligand-{offset + i}-poses.cif'
            if bool(count) != path.is_file():
                raise RuntimeError(f'Native pose summary disagrees with pose file for {component.stem}')
            row['heavy_atoms'] = heavy
            if count:
                row.update(status='docked', score=score, poses=count)
            self.entries.append((row, component, path if count else None))

    def finish(self):
        if not self.entries:
            return ''
        if self.worker is None:
            return write_shortlist_poses(self.args, self.command, self.directory, self.entries)
        lines = self.worker.diagnostic.splitlines(keepends=True)
        grid = next((line.rstrip('\n') for line in lines if line.startswith('Grid seconds ')), None)
        if grid is None:
            raise RuntimeError('Native pose worker is missing its completion summary')
        self.args.pose_dir.mkdir(parents=True, exist_ok=False)
        for row, component, path in self.entries:
            publish_pose(self.args, row, component, path)
        cache = (line.rstrip('\n') for line in lines if line.startswith('Grid cache loaded maps '))
        messages = ''.join(line for line in lines if not line.startswith(
            ('Preparation seconds ', 'Grid seconds ', 'Processed ligands ', 'Grid cache loaded maps ')))
        return '\n'.join((grid, *cache, f'Processed ligands {len(self.entries)}', messages))


def score_outcome(index, row, heavy, score, error):
    status = 'preparation_failed' if error is not None else 'no_pose' if score is None else 'docked'
    return dict(rank=index, id=row['id'], priority_score=row.get('score'),
                score=score, heavy_atoms=heavy, status=status, detail=error)


def shortlist_result(source_hash, center, size, results, timing, diagnostic, cache):
    result = dict(source_sha256=source_hash, requested=len(results),
                  prepared=sum(r['heavy_atoms'] is not None for r in results),
                  docked=sum(r['status'] == 'docked' for r in results),
                  pocket_center=center, pocket_size=size, timing=timing, native_summary=diagnostic, compounds=results)
    if cache:
        result['preparation_cache'] = cache.statistics()
    return result


def read_screen_geometry(payload):
    if payload.startswith(COMPRESSED_GEOMETRY):
        try:
            payload = zlib.decompress(payload[len(COMPRESSED_GEOMETRY):])
        except zlib.error:
            return None
    body, separator, checkpoint = payload.partition(b'\0')
    return (body, checkpoint) if body and separator and checkpoint else None


def checkpoint_batches(ranked, smiles, directory, pool, cache, *, embedding_iterations=None, defer_ccd=False):
    # Batch preparation runs ahead of scoring. Share the original future for
    # exact SMILES repeats in this batch or the immediately preceding one.
    previous_jobs = {}

    def queue(chunk):
        nonlocal previous_jobs
        jobs, ordered, fresh = {}, [], {}
        for index, row in chunk:
            text = smiles[row['id']]
            if text not in jobs:
                if text in previous_jobs:
                    jobs[text] = previous_jobs[text]
                elif cache and (geometry := cache.get(text, decode=read_screen_geometry)) is not None:
                    body, checkpoint = geometry
                    path = restore_ccd(directory, index, body, defer_ccd)
                    jobs[text] = None, (path, checkpoint, None)
                elif cache and (error := cache.get_failure(text)) is not None:
                    jobs[text] = None, (None, None, error)
                else:
                    future = pool.submit(_prepare_checkpoint, (index, text, directory), embedding_iterations)
                    jobs[text] = future, None
                    if cache:
                        fresh[text] = future
            ordered.append(jobs[text])
        previous_jobs = jobs
        return ordered, fresh

    def finish(chunk, jobs):
        ordered, fresh = jobs
        prepared = [future.result() if future is not None else ready for future, ready in ordered]
        if fresh:
            records, failures = [], {}
            for text, future in fresh.items():
                path, checkpoint, error = future.result()
                if path is not None:
                    key = cache.key(text)
                    header = f'data_{path.stem}\n'.encode()
                    geometry = ligand_body(path, header) + b'\0' + checkpoint
                    body = COMPRESSED_GEOMETRY + zlib.compress(geometry, level=1)
                    records.append((key, body, sha256(key + body).digest()))
                elif checkpoint is None and error in EMBEDDING_FAILURES:
                    failures[text] = error
            cache.save(records, failures=failures)
        return prepared

    return preparation_batches(enumerate(ranked, 1), queue, finish)


class ScreenSelection:
    def __init__(self, command, limit, score_cache=None):
        self.limit = limit
        self.heap, self.results = [], []
        self.saved = self.peak = 0
        self.worker = ScoreWorker(command, score_cache)
        self.scores = {}
        self.docking_wall = 0.0

    def score(self, stage, paths, pending):
        started = perf_counter()
        scores = {path: self.scores[path] for path in paths if path in self.scores}
        if pending:
            scores.update(zip(pending, self.worker.query(stage, pending), strict=True))
        self.scores = scores
        self.docking_wall += perf_counter() - started

    def select(self, index, row, geometry, tie):
        path, checkpoint, error = geometry
        heavy, score = self.scores[path] if path is not None else (None, None)
        result = score_outcome(index, row, heavy, score, error)
        result.update(screen_score=score, rescore_score=None, rescore_status=None, docking_rank=None)
        self.results.append(result)
        if score is None:
            return
        entry = (-score, -tie, -index, checkpoint)
        if len(self.heap) < self.limit:
            heapq.heappush(self.heap, entry)
            self.saved += len(checkpoint)
        elif entry[:3] > self.heap[0][:3]:
            dropped = heapq.heapreplace(self.heap, entry)
            self.saved += len(checkpoint) - len(dropped[3])
        self.peak = max(self.peak, self.saved)

    def finish(self, prepare_wall):
        checkpoints = {-negative_index: packed for _, _, negative_index, packed in sorted(self.heap, reverse=True)}
        return self.results, checkpoints, self.peak, prepare_wall, self.docking_wall, self.worker.diagnostic


def screen_many(targets, ranked, smiles, directory, pool, grid_cache, limit, cache=None, *,
                score_caches=None, embedding_iterations=None):
    """Prepare each batch once and hold it until every target has scored it."""
    prepare_wall = 0.0
    previous_paths = {}
    if score_caches is None:
        score_caches = [None] * len(targets)
    selections = [ScreenSelection(native_command(args, center, screening=True, grid_cache=grid_cache), limit, scores)
                  for (args, center), scores in zip(targets, score_caches, strict=True)]
    with ExitStack() as stage:
        batches = checkpoint_batches(ranked, smiles, directory, pool, cache, embedding_iterations=embedding_iterations,
                                     defer_ccd=all(s.worker.cache is not None for s in selections))
        for chunk, prepared, seconds in batches:
            prepare_wall += seconds
            # A reused future carries the same CCD path, which was removed after all targets scored it.
            paths = dict.fromkeys(path for path, _, _ in prepared if path is not None)
            pending = [path for path in paths if path not in previous_paths]
            for selection in selections:
                selection.score(stage, paths, pending)
            for path in pending:
                path.unlink()
            previous_paths = paths
            for (index, row), geometry in zip(chunk, prepared, strict=True):
                tie = int.from_bytes(sha256(row['id'].encode()).digest(), 'big') if geometry[0] is not None else 0
                for selection in selections:
                    selection.select(index, row, geometry, tie)
    return [selection.finish(prepare_wall) for selection in selections]


def screen_for_rescoring(args, center, ranked, smiles, directory, pool, grid_cache, limit, cache=None, *, score_cache=None):
    screened, = screen_many([(args, center)], ranked, smiles, directory, pool, grid_cache, limit, cache,
                            score_caches=[score_cache], embedding_iterations=getattr(args, 'embedding_iterations', None))
    return screened


def refine_checkpoints(args, center, results, checkpoints, smiles, directory, pool, grid_cache, cache, *, score_cache=None):
    refined_poses = []
    prepare_wall = docking_wall = 0.0
    diagnostic = ''
    command = native_command(args, center, grid_cache=grid_cache)
    worker = ScoreWorker(command, score_cache)
    pose_output = PoseOutput(args, command, directory) if args.pose_dir is not None else None
    queue = partial(queue_preparation, smiles=smiles, directory=directory, pool=pool, cache=cache,
                    prepare_ligand=_relax_checkpoint, checkpoints=checkpoints)
    finish = partial(finish_preparation, smiles=smiles, directory=directory, cache=cache,
                     cache_failures=False, defer_ccd=score_cache is not None and pose_output is None)
    items = ((index, results[index - 1]) for index in checkpoints)
    with ExitStack() as stage:
        for chunk, prepared, seconds in preparation_batches(items, queue, finish):
            prepare_wall += seconds
            paths = [path for path, _ in prepared if path is not None]
            started = perf_counter()
            scores = iter(())
            poses = []
            if paths and pose_output is None:
                scores = iter(worker.query(stage, paths))
            for (index, original), (path, error) in zip(chunk, prepared, strict=True):
                heavy, score = next(scores) if path is not None and pose_output is None else (None, None)
                result = score_outcome(index, {'id': original['id']}, heavy, score, error)
                if path is not None and pose_output is not None:
                    poses.append((result, path))
                    refined_poses.append(result)
                else:
                    add_rescore(original, result)
                    if path is not None:
                        path.unlink()
            if poses:
                pose_output.add(stage, poses)
            docking_wall += perf_counter() - started
    if refined_poses:
        started = perf_counter()
        diagnostic = pose_output.finish()
        docking_wall += perf_counter() - started
        for result in refined_poses:
            add_rescore(results[result['rank'] - 1], result)
    return prepare_wall, docking_wall, worker.diagnostic if pose_output is None else diagnostic


def add_rescore(screened, refined):
    screened.update(rescore_score=refined['score'], rescore_status=refined['status'],
                    rescore_detail=refined['detail'])
    for key in ('prepared_file', 'pose_file', 'poses'):
        if key in refined:
            screened[key] = refined[key]
    if refined['score'] is not None:
        screened.update(score=refined['score'], heavy_atoms=refined['heavy_atoms'])


def dock_cascade(args, started, ranked, smiles, source_hash, center, limit):
    embedding_iterations = getattr(args, 'embedding_iterations', None)
    with TemporaryDirectory(prefix='fixed-dock-shortlist-') as work, ExitStack() as stack:
        directory = Path(work)
        pool = preparation_pool(args, len(ranked), stack)
        grid_cache = getattr(args, 'grid_cache', None) or directory / 'maps'
        screen_directory = getattr(args, 'screen_cache', None)
        screen_cache = (PreparationCache(screen_directory, stack, screen=True, embedding_iterations=embedding_iterations)
                        if screen_directory else None)
        score_directory = getattr(args, 'score_cache', None)
        screened_scores = (NativeScoreCache(score_directory, stack,
                                            native_command(args, center, screening=True, include_maps=False))
                           if score_directory else None)
        screened = screen_for_rescoring(args, center, ranked, smiles, directory, pool, grid_cache, limit,
                                        screen_cache, score_cache=screened_scores)
        results, checkpoints, peak, prepare_wall, docking_wall, diagnostic = screened
        screen_seconds = perf_counter() - started
        cache = (PreparationCache(args.prep_cache, stack, embedding_iterations=embedding_iterations)
                 if getattr(args, 'prep_cache', None) else None)
        refined_scores = None
        if checkpoints:
            if score_directory and args.pose_dir is None:
                scoring = native_command(args, center, include_maps=False)
                refined_scores = NativeScoreCache(score_directory, stack, scoring)
            prepare, docked, rescore_log = refine_checkpoints(
                args, center, results, checkpoints, smiles, directory, pool, grid_cache,
                cache, score_cache=refined_scores)
            prepare_wall += prepare
            docking_wall += docked
            diagnostic = 'Screen\n' + diagnostic + '\nRescore\n' + rescore_log
    result = cascade_result(args, started, source_hash, center, limit, results, checkpoints, peak, prepare_wall,
                            docking_wall, diagnostic, screen_seconds, cache, screen_cache)
    if screened_scores is not None:
        result['native_score_cache'] = {'screen': screened_scores.statistics()}
        if refined_scores is not None:
            result['native_score_cache']['rescore'] = refined_scores.statistics()
    return result


def cascade_result(args, started, source_hash, center, limit, results, checkpoints, peak, prepare_wall,
                   docking_wall, diagnostic, screen_seconds, cache, screen_cache):
    ordered = (row for row in results if row['score'] is not None)
    for position, row in enumerate(sorted(ordered, key=lambda row: (row['rescore_score'] is None, row['score'],
                                                                    sha256(row['id'].encode()).digest())), 1):
        row['docking_rank'] = position
    result = shortlist_result(source_hash, center, args.size, results,
                              dict(preparation_wall=prepare_wall, docking_wall=docking_wall,
                                   total_wall=perf_counter() - started), diagnostic, cache)
    result['rescore'] = dict(requested=limit, selected=len(checkpoints),
                             scored=sum(row['rescore_score'] is not None for row in results),
                             screen_starts=SCREEN_STARTS, screen_wall=screen_seconds,
                             peak_checkpoint_bytes=peak)
    if (embedding_iterations := getattr(args, 'embedding_iterations', None)) is not None:
        result['embedding_iterations'] = embedding_iterations
    if screen_cache:
        result['screen_cache'] = screen_cache.statistics()
    return result


def dock(args):
    started = perf_counter()
    limit = getattr(args, 'rescore_top', None)
    if getattr(args, 'screen_cache', None) and limit is None:
        raise ValueError('--screen-cache requires --rescore-top')
    score_directory = getattr(args, 'score_cache', None)
    if score_directory and args.pose_dir is not None and limit is None:
        raise ValueError('--score-cache requires score-only output or a score-only first pass with --rescore-top')
    ranked, smiles, source_hash = load_candidates(args.shortlist, args.source,
                                                  source_index=getattr(args, 'source_index', None))
    center = pocket_center(args)
    if not all(map(math.isfinite, center)) or not all(math.isfinite(width) and width > 0 for width in args.size):
        raise ValueError('The pocket must have a finite center and positive finite widths')
    if args.pose_dir is not None and args.pose_dir.exists():
        raise ValueError(f'Pose directory already exists: {args.pose_dir}')
    if limit is not None:
        if getattr(args, 'embed_only', False):
            raise ValueError('--rescore-top uses force-field relaxation in the second pass and conflicts with --embed-only')
        return dock_cascade(args, started, ranked, smiles, source_hash, center, limit)
    command = native_command(args, center)
    results = []
    diagnostic = ''
    prepare_wall = docking_wall = 0.0
    embed_only = getattr(args, 'embed_only', False)
    embedding_iterations = getattr(args, 'embedding_iterations', None)
    prepare_ligand = partial(prepare, embed_only=embed_only, embedding_iterations=embedding_iterations)
    with TemporaryDirectory(prefix='fixed-dock-shortlist-') as work, ExitStack() as stack:
        directory = Path(work)
        pose_output = PoseOutput(args, command, directory) if args.pose_dir is not None else None
        pool = preparation_pool(args, len(ranked), stack)
        cache = (PreparationCache(args.prep_cache, stack, embed_only=embed_only, embedding_iterations=embedding_iterations)
                 if getattr(args, 'prep_cache', None) else None)
        scores_cache = (NativeScoreCache(score_directory, stack, native_command(args, center, include_maps=False))
                        if score_directory else None)
        worker = ScoreWorker(command, scores_cache)
        queue = partial(queue_preparation, smiles=smiles, directory=directory, pool=pool, cache=cache,
                        prepare_ligand=prepare_ligand)
        finish = partial(finish_preparation, smiles=smiles, directory=directory, cache=cache,
                         defer_ccd=scores_cache is not None)
        with ExitStack() as stage:
            for chunk, prepared, seconds in preparation_batches(enumerate(ranked, 1), queue, finish):
                prepare_wall += seconds
                paths = [path for path, _ in prepared if path is not None]
                queued = iter(())
                if paths and pose_output is None:
                    began = perf_counter()
                    queued = iter(worker.query(stage, paths))
                    docking_wall += perf_counter() - began
                poses = []
                for (index, row), (path, error) in zip(chunk, prepared, strict=True):
                    heavy, score = next(queued) if path is not None and pose_output is None else (None, None)
                    outcome = score_outcome(index, row, heavy, score, error)
                    results.append(outcome)
                    if path is not None:
                        if pose_output is None:
                            path.unlink()
                        else:
                            poses.append((outcome, path))
                if poses:
                    began = perf_counter()
                    pose_output.add(stage, poses)
                    docking_wall += perf_counter() - began
        if pose_output is not None:
            began = perf_counter()
            diagnostic = pose_output.finish()
            docking_wall += perf_counter() - began
    result = shortlist_result(source_hash, center, args.size, results,
                              dict(preparation_wall=prepare_wall, docking_wall=docking_wall,
                                   total_wall=perf_counter() - started),
                              worker.diagnostic if pose_output is None else diagnostic, cache)
    if scores_cache is not None:
        result['native_score_cache'] = scores_cache.statistics()
    if embedding_iterations is not None:
        result['embedding_iterations'] = embedding_iterations
    return result


def positive(text):
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return count


def add_embedding_argument(parser):
    def iterations(text):
        count = positive(text)
        if count > 2**32 - 1:
            raise argparse.ArgumentTypeError('embedding iterations exceed the RDKit parameter range')
        return count

    parser.add_argument('--embedding-iterations', type=iterations, metavar='N',
                        help='Limit ETKDG iterations in each of the two embedding attempts')


def apply_site_manifest(args):
    with args.site_manifest.open() as stream:
        site = json.load(stream)
    if not isinstance(site, dict):
        raise ValueError('Site manifest must contain an object')
    receptor, chain, center = (site.get(key) for key in ('receptor', 'docking_chain', 'center'))
    if (not isinstance(receptor, str) or not receptor or
            (chain is not None and (not isinstance(chain, str) or not chain)) or
            not isinstance(center, list) or len(center) != 3 or
            not all(type(value) in (int, float) and math.isfinite(value) for value in center)):
        raise ValueError('Site manifest needs a receptor path, a docking chain or null, and a finite XYZ center')
    args.receptor = args.site_manifest.parent / receptor
    args.chain = chain
    args.center = center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shortlist', type=Path, required=True)
    add_source_argument(parser)
    parser.add_argument('--fixed-dock', default='fixed-dock')
    parser.add_argument('--receptor', type=Path)
    parser.add_argument('--chain', help='Receptor label_asym_id')
    site = parser.add_mutually_exclusive_group(required=True)
    site.add_argument('--center', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    site.add_argument('--site-residues', nargs='+', metavar='LABEL_SEQ_ID')
    site.add_argument('--cocrystal-instance', metavar='LIGAND_LABEL_ASYM_ID')
    site.add_argument('--predicted-pockets', type=Path, help='P2Rank predictions CSV')
    site.add_argument('--site-manifest', type=Path, help='Prepared site.json from fixed-dock-site')
    parser.add_argument('--pocket-rank', type=positive, default=1)
    parser.add_argument('--size', nargs=3, type=float, default=(20, 20, 20))
    parser.add_argument('--threads', type=positive, default=4)
    parser.add_argument('--starts', type=positive, help='Override the native pose refinement budget')
    parser.add_argument('--grid-cache', type=Path, metavar='DIRECTORY', help='Reuse native receptor maps across runs')
    parser.add_argument('--diverse-conformers', action='store_true', help='Widen native ligand shape coverage')
    parser.add_argument('--staged', action='store_true', help='use staged native pose refinement')
    parser.add_argument('--workers', type=positive, default=4)
    add_embedding_argument(parser)
    parser.add_argument('--prep-cache', type=Path, metavar='DIRECTORY',
                        help='Cache prepared ligand inputs and deterministic embedding failures')
    parser.add_argument('--screen-cache', type=Path, metavar='DIRECTORY',
                        help='With --rescore-top, reuse successful first-pass ligand geometries')
    parser.add_argument('--score-cache', type=Path, metavar='DIRECTORY',
                        help='Reuse native score rows for the same prepared geometry and pocket')
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument('--embed-only', action='store_true', help='Use ETKDG geometry without force-field minimization')
    geometry.add_argument('--rescore-top', type=positive, metavar='N',
                          help='Screen with 48 starts, then relax and redock up to N compounds')
    parser.add_argument('--pose-dir', type=Path, help='Save candidate CCDs and pose mmCIF files in a new directory')
    parser.add_argument('--modes', type=positive, default=9, help='Maximum poses per candidate with --pose-dir')
    args = parser.parse_args()
    if args.site_manifest and (args.receptor is not None or args.chain is not None):
        parser.error('--site-manifest supplies the receptor and docking chain')
    if args.site_manifest is None and args.receptor is None:
        parser.error('--receptor is required unless using --site-manifest')
    if args.site_residues and not args.chain:
        parser.error('--site-residues requires --chain')
    try:
        if args.site_manifest:
            apply_site_manifest(args)
        result = dock(args)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
