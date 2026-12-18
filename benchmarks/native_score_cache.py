"""Reuse exact native scores for the same pocket, options and prepared CCD body."""

from contextlib import closing
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import platform
from shutil import which
import sqlite3
from struct import Struct


SCORE = Struct('>IBd')


def file_version(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def native_identity(command):
    executable = which(command[0])
    if executable is None:
        raise FileNotFoundError(f'Native docking executable {command[0]!r} was not found')
    _, flag, receptor, *options = command
    if flag != '--receptor':
        raise ValueError('Native score cache identity requires the receptor argument first')
    files = Path(executable), Path(receptor)
    identity = sha256(json.dumps((platform.system(), platform.release(), platform.machine(), options)).encode())
    versions = tuple(file_version(path) for path in files)
    for path in files:
        with path.open('rb') as stream:
            identity.update(file_digest(stream, 'sha256').digest())
    return identity.digest(), tuple(zip(files, versions, strict=True))


class CachedCCD:
    """A verified preparation-cache body with a batch-local destination."""

    def __init__(self, path, body):
        self.path = path
        self.body = body
        self.written = False

    def materialize(self):
        # Multiple target workers can need the same prepared geometry.
        if not self.written:
            self.path.write_bytes(f'data_{self.path.stem}\n'.encode() + self.body)
            self.written = True
        return self.path

    def unlink(self):
        if self.written:
            self.path.unlink()
            self.written = False


class NativeScoreCache:
    def __init__(self, directory, stack, command):
        self.prefix, self.inputs = native_identity(command)
        self.check_inputs()
        directory.mkdir(parents=True, exist_ok=True)
        self.db = stack.enter_context(closing(sqlite3.connect(directory / 'scores-v1.sqlite3', timeout=30)))
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (key BLOB NOT NULL PRIMARY KEY, '
                        'payload BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID')
        self.hits = self.misses = self.stored = self.invalid = 0

    def check_inputs(self):
        for path, version in self.inputs:
            if file_version(path) != version:
                raise RuntimeError(f'Native score cache input changed during docking: {path}')

    def key(self, path):
        if isinstance(path, CachedCCD):
            return self.body_key(path.body)
        header = f'data_{path.stem}\n'.encode()
        raw = path.read_bytes()
        if not raw.startswith(header):
            raise ValueError('Unexpected ligand CCD block header')
        return self.body_key(memoryview(raw)[len(header):])

    def body_key(self, body):
        # The generated block name is the output row label. Fixed Dock's
        # chemistry, placement schedule and objective depend on the body.
        digest = sha256(self.prefix)
        digest.update(body)
        return digest.digest()

    def query(self, paths, evaluate):
        self.check_inputs()
        keys = [self.key(path) for path in paths]
        if not keys:
            return []
        pending = dict(zip(keys, paths, strict=True))
        marks = ','.join('?' for _ in pending)
        scores = {}
        for key, payload, checksum in self.db.execute(
                f"SELECT key, CASE WHEN typeof(payload)='blob' AND length(payload)=? THEN payload END, "
                f"CASE WHEN typeof(checksum)='blob' AND length(checksum)=32 THEN checksum END "
                f'FROM scores WHERE key IN ({marks})', (SCORE.size, *pending)):
            if isinstance(payload, bytes) and len(payload) == SCORE.size and sha256(key + payload).digest() == checksum:
                heavy, flag, score = SCORE.unpack(payload)
                if heavy and ((flag == 1 and math.isfinite(score)) or (flag == 0 and score == 0)):
                    scores[key] = heavy, score if flag else None
                    continue
            self.invalid += 1
        hits = sum(key in scores for key in keys)
        self.hits += hits
        self.misses += len(keys) - hits
        needed = {key: path for key, path in pending.items() if key not in scores}
        records = []
        if needed:
            paths = [p.materialize() if isinstance(p, CachedCCD) else p for p in needed.values()]
            for key, (heavy, score) in zip(needed, evaluate(paths), strict=True):
                if not 0 < heavy < 2**32 or (score is not None and not math.isfinite(score)):
                    raise RuntimeError('Native scoring worker returned an invalid score summary')
                payload = SCORE.pack(heavy, score is not None, 0 if score is None else score)
                records.append((key, payload, sha256(key + payload).digest()))
                scores[key] = heavy, score
        self.check_inputs()
        if records:
            with self.db:
                self.db.executemany('INSERT OR REPLACE INTO scores VALUES (?, ?, ?)', records)
            self.stored += len(records)
        return [scores[key] for key in keys]

    def statistics(self):
        return dict(hits=self.hits, misses=self.misses, stored=self.stored, invalid=self.invalid)
