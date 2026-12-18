"""Read legacy CSR archives and packed 2D fingerprint segments."""

import json
import struct
from zipfile import BadZipFile

import numpy as np

RADIUS = 2
FEATURES = 2048
SHARD_ROWS = 4096
FORMAT = 'merged-11-5-v1'
# Little endian. A header, uint16 row lengths, uint16 codes, uint32
# (position, count) overflow pairs and a fixed-width byte string per ID.
_HEADER = struct.Struct('<4sIIIII')


def metadata(cache):
    description = json.loads((cache / 'manifest.json').read_text())
    if not isinstance(description, dict):
        raise ValueError('Expected a fingerprint cache manifest')
    if 'format' in description and description['format'] != FORMAT:
        raise ValueError('Unsupported fingerprint cache format')
    if (type(description.get('features')) is not int or description['features'] != FEATURES
            or type(description.get('radius')) is not int or description['radius'] != RADIUS
            or description.get('include_chirality') is not False):
        raise ValueError('Unsupported fingerprint cache features')
    for key in ('rows', 'shards'):
        if type(description.get(key)) is not int or description[key] < 1:
            raise ValueError(f'Invalid fingerprint cache {key}')
    for key in ('invalid_or_malformed', 'nonzero_features', 'bytes_on_disk'):
        if key in description and (type(description[key]) is not int or description[key] < 0):
            raise ValueError(f'Invalid fingerprint cache {key}')
    if 'nonzero_features' in description:
        if not description['rows'] <= description['nonzero_features'] <= FEATURES * description['rows']:
            raise ValueError('Invalid fingerprint feature count')
    digest = description.get('source_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Invalid fingerprint cache source hash')
    if description.get('format') == FORMAT and description['rows'] > SHARD_ROWS * description['shards']:
        raise ValueError('Fingerprint row count exceeds packed capacity')
    return description


def write_packed(path, shard):
    """Encode a shard produced by make_shard, preserving original feature order."""
    ids, counts = shard['ids'], shard['counts']
    lengths = np.diff(shard['indptr']).astype('<u2')
    # 11 bits identify the column. The other 5 encode counts 1 through 32.
    # Outliers use a zero low field and an exact 32-bit count in a side table.
    positions = np.flatnonzero(counts > 32)
    overflow = np.empty((len(positions), 2), dtype='<u4')
    if len(positions):
        overflow[:, 0] = positions
        overflow[:, 1] = counts[positions]
        counts = counts.copy()
        counts[positions] = 1
    codes = (shard['indices'] << 5).astype('<u2', copy=False)
    codes |= (counts - 1).astype('<u2', copy=False)
    with path.open('xb') as stream:
        stream.write(_HEADER.pack(b'M115', len(ids), len(codes), ids.itemsize, len(positions), 0))
        for part in (lengths, codes, overflow, ids):
            if part.size:
                stream.write(memoryview(part).cast('B'))
        return stream.tell()


def _packed(path, fields):
    with path.open('rb') as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError(f'Truncated fingerprint header in {path}')
        magic, rows, pairs, width, extras, reserved = _HEADER.unpack(header)
        id_offset = _HEADER.size + 2 * (rows + pairs) + 8 * extras
        if (magic != b'M115' or reserved or rows > SHARD_ROWS or not rows <= pairs <= rows * FEATURES
                or not 1 <= width <= np.iinfo(np.int32).max or extras > pairs
                or stream.seek(0, 2) != id_offset + rows * width):
            raise ValueError(f'Invalid or truncated fingerprint segment {path}')
        # Read ID bytes separately, so a shortlist never pins feature buffers.
        stream.seek(id_offset)
        ids = np.frombuffer(stream.read(rows * width), dtype=f'S{width}', count=rows)
        if fields == 'ids':
            return {'ids': ids}
        stream.seek(_HEADER.size)
        content = stream.read(id_offset - _HEADER.size)
    lengths = np.frombuffer(content, dtype='<u2', count=rows)
    ptr = np.empty(rows + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(lengths, dtype=np.int32, out=ptr[1:])
    if ptr[-1] != pairs or np.any(lengths == 0) or np.any(lengths > FEATURES):
        raise ValueError(f'Inconsistent fingerprint row lengths in {path}')
    codes = np.frombuffer(content, dtype='<u2', count=pairs, offset=2 * rows)
    data = dict(ids=ids, indptr=ptr, indices=codes >> 5)
    if fields == 'counts':
        counts = (codes & 31) + 1
        if extras:
            side = np.frombuffer(content, dtype='<u4', count=2 * extras, offset=2 * (rows + pairs))
            positions, values = side[::2], side[1::2]
            if (np.any(positions >= pairs) or np.any(positions[1:] <= positions[:-1])
                    or np.any(values <= 32) or np.any(codes[positions] & 31)):
                raise ValueError(f'Invalid fingerprint count exceptions in {path}')
            if values.max() > np.iinfo(np.uint16).max:
                counts = counts.astype(np.uint32)
            counts[positions] = values
        data['counts'] = counts
    return data


def _legacy(path, fields):
    names = ['ids']
    if fields != 'ids':
        names.extend(('indices', 'indptr'))
    if fields == 'counts':
        names.append('counts')
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in names}
    except (KeyError, EOFError, TypeError, BadZipFile) as error:
        raise ValueError(f'Invalid fingerprint archive {path}') from error
    if fields != 'ids':
        ptr, cols = data['indptr'], data['indices']
        if (ptr.shape != (data['ids'].size + 1,) or ptr.dtype.kind not in 'iu'
                or cols.ndim != 1 or cols.dtype.kind not in 'iu' or ptr[0] != 0 or ptr[-1] != len(cols)
                or np.any(ptr[1:] <= ptr[:-1]) or np.any(cols < 0) or np.any(cols >= FEATURES)):
            raise ValueError(f'Malformed fingerprint indices in {path}')
        if fields == 'counts':
            counts = data['counts']
            if counts.shape != cols.shape or counts.dtype.kind not in 'iu' or np.any(counts <= 0):
                raise ValueError(f'Malformed fingerprint counts in {path}')
    return data


def read_shard(cache, manifest, index, *, fields):
    """Return IDs alone, binary CSR columns/offsets, or complete count features."""
    if fields not in ('ids', 'binary', 'counts'):
        raise ValueError('Unsupported fingerprint field selection')
    if 'format' not in manifest:
        data = _legacy(cache / f'{index:06d}.npz', fields)
    elif manifest['format'] == FORMAT:
        data = _packed(cache / f'{index:06d}.seg', fields)
    else:
        raise ValueError('Unsupported fingerprint cache format')
    ids = data['ids']
    if ids.ndim != 1 or ids.dtype.kind != 'S' or np.any(ids == b''):
        raise ValueError('Invalid fingerprint IDs')
    return data
