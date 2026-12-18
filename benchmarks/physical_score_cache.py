"""Store verified score rows for an exact receptor and preparation recipe."""

from contextlib import closing
from hashlib import sha256
import math
import sqlite3

from native_score_cache import file_version, native_identity


def decode(payload):
    try:
        heavy, native, physical, poses = payload.decode('ascii').split('\t')
        if int(heavy) > 0 and 1 <= int(poses) <= 9 and all(map(math.isfinite, (float(native), float(physical)))):
            return heavy, native, physical, poses
    except (AttributeError, ValueError):
        pass
    return ()


class PhysicalScoreCache:
    def __init__(self, directory, stack, args, preparation):
        native, self.inputs = native_identity([args.scorer, '--receptor', args.receptor,
                                               args.chain, *args.center, str(args.docking_workers)])
        self.prefix = sha256(b'physical-smiles-v1\0' + native + preparation.prefix).digest()
        self.check_inputs()
        self.db = stack.enter_context(closing(sqlite3.connect(directory / 'physical-scores-v1.sqlite3', timeout=30)))
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (key BLOB NOT NULL PRIMARY KEY, '
                        'payload BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID')
        self.hits = self.stored = self.invalid = 0

    def check_inputs(self):
        for path, version in self.inputs:
            if file_version(path) != version:
                raise RuntimeError(f'Physical score cache input changed during docking: {path}')

    def lookup(self, chunk):
        keys = {index: sha256(self.prefix + entry['smiles'].encode()).digest() for index, entry in chunk}
        marks = ','.join('?' for _ in keys)
        hits = {}
        selected = ('SELECT key, CASE WHEN typeof(payload)=\'blob\' AND length(payload) <= 160 THEN payload END, '
                    'CASE WHEN typeof(checksum)=\'blob\' AND length(checksum)=32 THEN checksum END '
                    f'FROM scores WHERE key IN ({marks})')
        for key, payload, checksum in self.db.execute(selected, tuple(keys.values())):
            if (payload is not None and sha256(key + payload).digest() == checksum
                    and (score := decode(payload))):
                hits[key] = score
            else:
                self.invalid += 1
        result = {index: (key.hex(), hits.get(key, ())) for index, key in keys.items()}
        self.hits += sum(bool(score) for _, score in result.values())
        return result

    def save(self, key, fields):
        payload = '\t'.join(fields).encode('ascii')
        if decode(payload):
            raw = bytes.fromhex(key)
            self.db.execute('INSERT OR REPLACE INTO scores VALUES (?, ?, ?)',
                            (raw, payload, sha256(raw + payload).digest()))
            self.stored += 1
