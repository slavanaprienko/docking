"""Load the optional exact native binary fingerprint scorer."""

import ctypes
from functools import lru_cache
from pathlib import Path
from shutil import which
import sys
from weakref import finalize

import numpy as np


@lru_cache(maxsize=1)
def _library():
    if sys.platform == 'darwin':
        name = 'libfixed_dock_tanimoto.dylib'
    elif sys.platform == 'win32':
        name = 'fixed_dock_tanimoto.dll'
    else:
        name = 'libfixed_dock_tanimoto.so'
    paths = [Path(__file__).resolve().parent, Path.home() / '.local' / 'lib']
    executable = which('fixed-dock')
    if executable:
        binary_dir = Path(executable).resolve().parent
        paths.extend((binary_dir, binary_dir.parent / 'lib'))
    ints = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags='C_CONTIGUOUS')
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    for directory in paths:
        candidate = directory / name
        if not candidate.is_file():
            continue
        try:
            library = ctypes.CDLL(str(candidate))
            library.fixed_dock_tanimoto_abi.argtypes = []
            library.fixed_dock_tanimoto_abi.restype = ctypes.c_uint32
            if library.fixed_dock_tanimoto_abi() != 1:
                continue
            library.fixed_dock_tanimoto_prepare.argtypes = [ints, ints, ctypes.c_uint]
            library.fixed_dock_tanimoto_prepare.restype = ctypes.c_void_p
            library.fixed_dock_tanimoto_release.argtypes = [ctypes.c_void_p]
            library.fixed_dock_tanimoto_release.restype = None
            library.fixed_dock_tanimoto_score.argtypes = [ctypes.c_void_p, ints, ints, ctypes.c_uint,
                                                         ctypes.c_uint, doubles]
            library.fixed_dock_tanimoto_score.restype = None
        except (AttributeError, OSError):
            continue
        return library
    return None


def _offsets_and_indices(matrix):
    return (np.ascontiguousarray(matrix.indptr, dtype=np.int32),
            np.ascontiguousarray(matrix.indices, dtype=np.int32))


class PackedReferences:
    @classmethod
    def prepare(cls, references):
        refs, bits = references.shape
        if bits != 2048 or not 24 <= refs <= 16384:
            return None
        library = _library()
        if library is None:
            return None
        handle = library.fixed_dock_tanimoto_prepare(*_offsets_and_indices(references), refs)
        return cls(library, handle) if handle else None

    def __init__(self, library, handle):
        self.library = library
        self.handle = handle
        finalize(self, library.fixed_dock_tanimoto_release, handle)

    def score(self, queries, cutoff=0):
        result = np.empty(queries.shape[0], dtype=np.float64)
        self.library.fixed_dock_tanimoto_score(self.handle, *_offsets_and_indices(queries),
                                             len(result), cutoff, result)
        return result
