#!/usr/bin/env python3
"""Rerank target-specific shortlists with shared lookups and molecular features."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from dock_shortlist import positive, read_shortlist
from rerank_shortlist import rerank_rows
from source_index import add_source_argument, find_smiles


@dataclass(frozen=True)
class Target:
    identity: str
    known: Path
    rows: list
    ids: set
    keep: int


def load_panel(panel, keep):
    document = json.loads(panel.read_text(encoding='utf-8'))
    entries = document.get('targets') if isinstance(document, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('The panel needs a nonempty targets array')
    targets = []
    identities = set()
    source_hash = None
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Each panel target must be an object')
        identity, known, shortlist = (entry.get(field) for field in ('id', 'known', 'shortlist'))
        if any(not isinstance(value, str) or not value.strip() for value in (identity, known, shortlist)):
            raise ValueError('Each target needs an id, a known measurements path, and a shortlist path')
        if identity in identities:
            raise ValueError(f'Duplicate target ID {identity}')
        identities.add(identity)
        budget = entry.get('keep', keep)
        if type(budget) is not int or budget <= 0:
            raise ValueError(f'Target {identity} needs a positive keep budget')
        rows, ids, checksum = read_shortlist(panel.parent / shortlist)
        if source_hash is None:
            source_hash = checksum
        if source_hash != checksum:
            raise ValueError(f'Shortlist for {identity} uses a different SMILES source')
        targets.append(Target(identity, panel.parent / known, rows, ids, budget))
    return targets, source_hash


def rerank_panel(panel, source, out_dir, keep, *, source_index=None, workers=4, feature_cache=None):
    start = perf_counter()
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f'Output directory already exists: {out_dir}')
    targets, source_hash = load_panel(panel, keep)
    wanted = set().union(*(target.ids for target in targets))
    structures = find_smiles(source, source_hash, wanted, source_index=source_index)
    absent = wanted - structures.keys()
    if absent:
        for target in targets:
            if target.ids & absent:
                raise ValueError(f'Shortlist for {target.identity} contains IDs missing from the source library')
    smiles = {identity.decode(): text.decode() for identity, text in structures.items()}
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as temporary:
        scratch = Path(temporary)
        staged = scratch / 'results'
        staged.mkdir()
        cache = feature_cache if feature_cache is not None else scratch / 'features.sqlite3'
        if feature_cache is not None and cache.resolve().is_relative_to(out_dir.resolve()):
            cache = staged / cache.resolve().relative_to(out_dir.resolve())
        entries = []
        for ordinal, target in enumerate(targets, 1):
            try:
                result = rerank_rows(target.known, target.rows, smiles, source_hash, target.keep,
                                     workers=workers, feature_cache=cache)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                raise ValueError(f'Target {target.identity}: {error}') from error
            name = f'{ordinal:06d}.json'
            (staged / name).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            entries.append(dict(id=target.identity, shortlist=name, returned=result['returned']))
        manifest = dict(cache_source_sha256=source_hash, targets=entries, unique_source_ids=len(wanted),
                        wall_seconds=perf_counter() - start)
        (staged / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(f'Output directory already exists: {out_dir}')
        staged.rename(out_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', required=True, type=Path, help='JSON array of jobs under targets')
    add_source_argument(parser)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--keep', required=True, type=positive, help='default per-target retention budget')
    parser.add_argument('--workers', type=positive, default=4, help='parallel fingerprint workers (default 4)')
    parser.add_argument('--feature-cache', type=Path, help='persistent SQLite cache shared across panel targets')
    args = parser.parse_args()
    try:
        manifest = rerank_panel(args.panel, args.source, args.out_dir, args.keep, source_index=args.source_index,
                                workers=args.workers, feature_cache=args.feature_cache)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
