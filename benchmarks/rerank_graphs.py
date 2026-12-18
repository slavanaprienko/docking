"""Cache canonical identities and exact Morgan features for shortlisted SMILES."""

from contextlib import closing, contextmanager
from hashlib import sha256
import sqlite3

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from scipy import sparse

from rerank_fingerprints import bulk_fingerprints

_COUNTS = np.dtype([('bit', '<u2'), ('count', '<u4')])


def parse(text, error):
    molecule = Chem.MolFromSmiles(text)
    if molecule is None:
        raise ValueError(error)
    return Chem.MolToSmiles(molecule, isomericSmiles=True), molecule


def _packed_counts(fingerprint):
    values = sorted(fingerprint.GetNonzeroElements().items())
    return np.asarray(values, dtype=_COUNTS).tobytes()


def _checksum(key, canonical, counts, bits):
    text = canonical.encode()
    return sha256(key + len(text).to_bytes(8, 'little') + text + counts + bits).digest()


class MolecularGraphs:
    def __init__(self, db, generator, width):
        self.db = db
        self.generator = generator
        self.width = width
        self.rows = {}
        self.parsed = {}
        recipe = ('morgan-graph-v1', rdBase.rdkitVersion, rdBase.rdkitBuild,
                  generator.GetInfoString(), str(Chem.GetUseLegacyStereoPerception()),
                  str(Chem.GetAllowNontetrahedralChirality()))
        self.prefix = sha256('\n'.join(recipe).encode()).digest()
        self.db.execute('CREATE TABLE IF NOT EXISTS morgan_graphs ('
                        'key BLOB PRIMARY KEY, canonical TEXT NOT NULL, counts BLOB NOT NULL, '
                        'bits BLOB NOT NULL, checksum BLOB NOT NULL) WITHOUT ROWID')

    def _key(self, text):
        return sha256(self.prefix + text.encode()).digest()

    def resolve(self, text, error):
        if text not in self.rows:
            key = self._key(text)
            row = self.db.execute('SELECT canonical, counts, bits, checksum FROM morgan_graphs WHERE key=?',
                                  (key,)).fetchone()
            data = None
            if row is not None:
                canonical, counts, bits, checksum = row
                if (isinstance(canonical, str) and isinstance(counts, bytes)
                        and len(counts) <= _COUNTS.itemsize * self.width and len(counts) % _COUNTS.itemsize == 0
                        and isinstance(bits, bytes) and (len(bits) == self.width // 8 or (not bits and not counts))
                        and _checksum(key, canonical, counts, bits) == checksum):
                    data = canonical, counts, bits
            self.rows[text] = data
            if data is None:
                self.parsed[text] = parse(text, error)
        cached = self.rows[text]
        return (cached[0], None) if cached is not None else self.parsed[text]

    def molecule(self, text):
        # A graph hit may accompany a missing or corrupt path row.
        if text not in self.parsed:
            self.parsed[text] = parse(text, 'Cached graph SMILES cannot be parsed')
        return self.parsed[text][1]

    def fingerprints(self, texts, workers):
        selected = dict.fromkeys(texts)
        missing = [text for text in selected if not self.rows[text] or not self.rows[text][2]]
        inserts = []
        if missing:
            molecules = [self.molecule(text) for text in missing]
            generator = self.generator
            bulk = getattr(generator, 'GetCountFingerprints', None)
            parallel = workers if len(molecules) >= 128 else 1
            counts = (bulk(molecules, parallel) if bulk else
                      [generator.GetCountFingerprint(molecule) for molecule in molecules])
            bits = bulk_fingerprints(generator, molecules, workers)
            for text, count, bit in zip(missing, counts, bits, strict=True):
                key = self._key(text)
                record = self.parsed[text][0], _packed_counts(count), DataStructs.BitVectToBinaryText(bit)
                self.rows[text] = record
                inserts.append((key, *record, _checksum(key, *record)))
        # Remember identities of discarded aliases without paying for their features.
        identities = []
        for text, (canonical, _) in self.parsed.items():
            if self.rows[text] is None:
                key = self._key(text)
                identities.append((key, canonical, b'', b'', _checksum(key, canonical, b'', b'')))
        if inserts or identities:
            with self.db:
                self.db.executemany('INSERT OR REPLACE INTO morgan_graphs VALUES (?, ?, ?, ?, ?)', inserts)
                self.db.executemany('INSERT OR IGNORE INTO morgan_graphs VALUES (?, ?, ?, ?, ?)', identities)
        records = [self.rows[text] for text in texts]
        return records, dict(hits=len(selected) - len(missing), misses=len(missing))


@contextmanager
def open_graphs(cache, generator, width):
    if cache is None:
        yield None
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache, timeout=30)) as db:
        yield MolecularGraphs(db, generator, width)


def count_matrix(records, width):
    counts = [record[1] for record in records]
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum([len(row) // _COUNTS.itemsize for row in counts], out=offsets[1:])
    pairs = np.frombuffer(b''.join(counts), dtype=_COUNTS)
    if np.any(pairs['bit'] >= width) or np.any(pairs['count'] == 0):
        raise ValueError('Malformed cached Morgan count fingerprint')
    return sparse.csr_matrix((pairs['count'].astype(np.float64), pairs['bit'].astype(np.int32), offsets),
                             shape=(len(counts), width))
