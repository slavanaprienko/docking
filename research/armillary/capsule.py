"""Lossless, content-addressed float32 descriptor and float64 geometry cache."""

from ctypes import CDLL, c_uint, c_int, c_size_t, c_void_p, create_string_buffer
from ctypes.util import find_library
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

MAX_BYTES = 96 << 20


@lru_cache(maxsize=1)
def zstd():
    lib = find_library("zstd")
    for home in ("/opt/homebrew", "/usr/local"):
        path = Path(home) / "opt/zstd/lib/libzstd.dylib"
        if not lib and path.is_file():
            lib = str(path)
    if not lib:
        raise RuntimeError("Need the system zstd library for the research cache")
    z = CDLL(lib)
    z.ZSTD_compressBound.argtypes = [c_size_t]
    z.ZSTD_compressBound.restype = c_size_t
    codec = [c_void_p, c_size_t, c_void_p, c_size_t]
    z.ZSTD_compress.argtypes = codec + [c_int]
    z.ZSTD_compress.restype = c_size_t
    z.ZSTD_decompress.argtypes = codec
    z.ZSTD_decompress.restype = c_size_t
    z.ZSTD_isError.argtypes = [c_size_t]
    z.ZSTD_isError.restype = c_uint
    return z


def encode(**items):
    if not items or any(np.asarray(x).dtype.kind not in "fibu" for x in items.values()):
        raise ValueError("Expected numeric arrays")
    buf = BytesIO()
    np.savez(buf, **items)
    raw = buf.getvalue()
    n = len(raw)
    if not 0 < n <= MAX_BYTES:
        raise ValueError("Invalid case size")
    z = zstd()
    dst = create_string_buffer(z.ZSTD_compressBound(n))
    size = z.ZSTD_compress(dst, len(dst), raw, n, 2)
    if z.ZSTD_isError(size):
        raise ValueError("Compression failed")
    return n.to_bytes(4, "little") + dst[:size]


def decode(data):
    n = int.from_bytes(data[:4], "little")
    if not 0 < n <= MAX_BYTES:
        raise ValueError("Unexpected case size")
    z = zstd()
    dst = create_string_buffer(n)
    if z.ZSTD_decompress(dst, n, data[4:], len(data) - 4) != n:
        raise ValueError("Decompression failed")
    with np.load(BytesIO(dst.raw), allow_pickle=False) as f:
        return dict(f)


def filename(root, idx):
    if not 0 <= idx < 100000:
        raise ValueError("Bad position")
    return Path(root) / f"{idx:05d}.npz.zst"


def put(root, idx, **items):
    file = filename(root, idx)
    raw = encode(**items)
    with file.open("xb") as stream:
        stream.write(raw)
    return dict(index=idx, sha256=sha256(raw).hexdigest(), length=len(raw))


def get(root, row):
    path = filename(root, row["index"])
    if path.is_symlink() or path.stat().st_size != row["length"]:
        raise ValueError("Unrecognized capsule")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Case changed")
    return decode(raw)
