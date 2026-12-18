#!/usr/bin/env python3
"""Dock and rank small batches in one persistent template-guided screening session."""

import argparse
import json
from pathlib import Path
import os
import struct
import subprocess
import sys

import numpy as np

from rank_template import Matcher, Pool, digest, load_donors, positive, query_component, rank_pool


MAGIC = b'FDPWIRE1'
FRAME_LIMIT = 64 * 1024 * 1024
BATCH_LIMIT = 32


def read_exact(stream, count):
    content = stream.read(count)
    if len(content) != count:
        raise EOFError('native worker closed the candidate stream')
    return content


def frame(stream, code, graph):
    def read_word():
        return struct.unpack('<I', read_exact(stream, 4))[0]

    def read_text():
        size = read_word()
        if size > 65535:
            raise ValueError('invalid candidate name length')
        return read_exact(stream, size).decode()

    count, heavy = struct.unpack('<II', read_exact(stream, 8))
    nbytes = count * (2 + 3 * heavy) * 4
    if heavy != graph.GetNumAtoms() or nbytes > FRAME_LIMIT or read_text() != code:
        raise ValueError('candidate frame does not match the query CCD')
    names = {read_text(): i for i in range(heavy)}
    expected = [atom.GetProp('ccd_name') for atom in graph.GetAtoms()]
    if set(expected) != names.keys() or len(names) != heavy:
        raise ValueError('candidate frame atom names do not match the query CCD')
    if count == 0:
        return None
    data = np.frombuffer(read_exact(stream, nbytes), dtype='<f4').reshape(count, 2 + 3 * heavy).astype(float)
    if not np.isfinite(data).all() or (data[:, 1] > 0).any():
        raise ValueError('candidate frame has invalid scores or coordinates')
    xyz = data[:, 2:].reshape(count, heavy, 3)
    atom_order = [names[name] for name in expected]
    if any(i != index for i, index in enumerate(atom_order)):
        xyz = xyz[:, atom_order, :]
    return Pool(np.arange(1, count + 1), data[:, 0], data[:, 1], xyz)


class Native:
    def __init__(self, args, prepared):
        self.command = [args.engine, '--receptor', str(args.receptor), '--chain', prepared['receptor_chain'],
                        '--center', *map(str, prepared['center']), '--size', *map(str, args.size),
                        '--spacing', str(args.spacing), '--starts', str(args.starts), '--steps', str(args.steps),
                        '--threads', str(args.threads), '--seed', str(args.seed),
                        '--ligand-list', '-', '--candidate-stream']
        if args.grid_cache:
            self.command += ['--grid-cache', str(args.grid_cache)]
        if args.staged:
            self.command.append('--staged')
        self.process = None

    def send(self, paths):
        if self.process is None:
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            if read_exact(self.process.stdout, len(MAGIC)) != MAGIC:
                raise ValueError('unexpected native candidate stream format')
        request = b''.join(path + b'\n' for path in paths) + b'\n'
        self.process.stdin.write(request)
        self.process.stdin.flush()

    def stop(self, abort=False):
        if self.process is None:
            return
        process, self.process = self.process, None
        if abort and process.poll() is None:
            process.kill()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        process.stdout.close()
        process.wait()


def ligand_entry(path):
    file = Path(path).resolve(strict=True)
    encoded = os.fsencode(file)
    if any(byte in encoded for byte in (b'\n', b'\r')) or not file.is_file():
        raise ValueError('ligand path must name a regular CCD file on one line')
    code, graph, connectivity = query_component(file)
    return encoded, code, graph, connectivity


def dock_batch(native, receiver, donors, paths, matcher, limit):
    jobs = []
    results = [None] * len(paths)
    for i, path in enumerate(paths):
        try:
            jobs.append((i, ligand_entry(path)))
        except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
            results[i] = dict(error=str(error))
    if not jobs:
        return results
    try:
        native.send([entry[0] for _, entry in jobs])
        for i, (_, code, graph, connectivity) in jobs:
            pool = frame(native.process.stdout, code, graph)
            if pool is None:
                results[i] = dict(error='no valid refined candidate fit inside the search box')
            else:
                results[i] = dict(result=rank_pool(receiver, donors, code, graph, connectivity, pool, matcher, limit))
    except (EOFError, OSError, ValueError, RuntimeError) as error:
        native.stop(abort=True)
        for i, _ in jobs:
            if results[i] is None:
                results[i] = dict(error=str(error))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--receptor', type=Path, required=True, help='the same receptor used to prepare the templates')
    parser.add_argument('--engine', default=os.environ.get('FIXED_DOCK_TEMPLATE_PIPE', 'fixed-dock-template-pipe'))
    parser.add_argument('--matcher', default=os.environ.get('FIXED_DOCK_TEMPLATE_MATCHER'))
    parser.add_argument('--size', nargs=3, type=float, default=[20, 20, 20])
    parser.add_argument('--spacing', type=float, default=0.375)
    parser.add_argument('--starts', type=positive, default=48)
    parser.add_argument('--threads', type=positive, default=4)
    parser.add_argument('--steps', type=positive, default=36)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--limit', type=positive, default=9)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--grid-cache', type=Path)
    args = parser.parse_args()
    try:
        prepared = json.loads(args.prepared.read_text())
        if digest(args.receptor) != prepared['receptor_sha256']:
            raise ValueError('receptor contents do not match the prepared template frame')
        if not np.isfinite([*prepared['center'], *args.size, args.spacing]).all() or min(args.size) <= 0:
            raise ValueError('search box coordinates and spacing must be finite and box widths positive')
        if not (args.spacing >= 0.01 and 0 <= args.seed < 2 ** 64 and args.threads <= 256 and args.starts <= 100000):
            raise ValueError('invalid native spacing, seed or search budget')
        receiver, donors = load_donors(args.prepared)
        matcher = Matcher(args.matcher)
        native = Native(args, prepared)
    except (KeyError, ValueError, OSError, RuntimeError, TypeError) as error:
        parser.exit(1, f'fixed-dock-rank-template-stream: {error}\n')

    maximum = BATCH_LIMIT if args.starts <= 512 else 1
    try:
        for line in sys.stdin:
            request_id = None
            try:
                request = json.loads(line)
                request_id = request['id']
                if 'ligand' in request and 'ligands' not in request:
                    response = dock_batch(native, receiver, donors, [request['ligand']], matcher, args.limit)[0]
                else:
                    paths = request['ligands']
                    if not isinstance(paths, list) or not paths:
                        raise ValueError('ligands must be a nonempty list of CCD paths')
                    records = []
                    for start in range(0, len(paths), maximum):
                        records.extend(dock_batch(native, receiver, donors, paths[start:start + maximum], matcher, args.limit))
                    response = dict(results=records)
            except (KeyError, TypeError, ValueError) as error:
                response = dict(error=str(error))
            print(json.dumps(dict(id=request_id, **response), separators=(',', ':'), allow_nan=False), flush=True)
    except BaseException:
        native.stop(abort=True)
        raise
    finally:
        native.stop()


if __name__ == '__main__':
    main()
