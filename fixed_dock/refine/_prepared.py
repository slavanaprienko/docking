"""Bound receptor data reuse to a library run and to unchanged input bytes."""

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path


_active = ContextVar("fixed_dock_prepared_receptor", default=None)


@contextmanager
def reuse_receptor():
    """Reuse receptor descriptors across ligands in this scope.

    Cache only the most recent receptor and chain, never ligand geometry,
    docking output or a pose-dependent receptor coordinate frame.
    """
    token = _active.set({})
    try:
        yield
    finally:
        _active.reset(token)


def prepared(reader, path, chain):
    cache = _active.get()
    if cache is None:
        return reader(path, chain)
    path = Path(path)
    signature = (path.resolve(), chain, sha256(path.read_bytes()).digest())
    if cache.get("source") != signature:
        cache.clear()
        cache["source"] = signature
    if reader not in cache:
        result = reader(path, chain)
        if sha256(path.read_bytes()).digest() != signature[-1]:
            raise ValueError("Receptor changed during preparation")
        cache[reader] = result
    return cache[reader]
