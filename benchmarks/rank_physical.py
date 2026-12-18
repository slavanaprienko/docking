"""Rank a prepared compound library using native and physical score columns."""

import argparse
import csv
from contextlib import nullcontext
import math
import sys

import numpy as np
from scipy.stats import rankdata


COLUMNS = ('key', 'heavy', 'native', 'physical', 'poses')


def rank(native, physical, early_count):
    """Use mean ranks for the first selections, then fill by native energy."""
    prepared = np.flatnonzero(np.isfinite(native))
    failed = np.flatnonzero(~np.isfinite(native))
    count = min(len(prepared), early_count)
    mean = rankdata(native[prepared]) + rankdata(-physical[prepared])
    prefix = np.argsort(mean, kind='stable')[:count]
    order = np.argsort(native[prepared], kind='stable')
    selected = np.zeros(len(prepared), dtype=bool)
    selected[prefix] = True
    return np.concatenate((prepared[prefix], prepared[order[~selected[order]]], failed))


def read_table(source):
    records = csv.reader(source, delimiter='\t')
    if tuple(next(records, ())) != COLUMNS:
        raise ValueError('Expected a score table from fixed-dock-screen-physical')
    keys = set()
    rows, native, physical = [], [], []
    for number, row in enumerate(records, 2):
        if len(row) != len(COLUMNS) or not row[0] or row[0] in keys:
            raise ValueError(f'Invalid row or duplicate compound key on line {number}')
        key, heavy, energy, contact, poses = row
        try:
            heavy, poses = int(heavy), int(poses)
            if poses == 0 and (energy, contact) == ('NA', 'NA') and heavy >= 0:
                value, score = np.nan, np.nan
            elif poses > 0 and heavy > 0:
                value, score = float(energy), float(contact)
                if not math.isfinite(value) or not math.isfinite(score):
                    raise ValueError
            else:
                raise ValueError
        except ValueError as error:
            raise ValueError(f'Inconsistent scores or counts on line {number}') from error
        keys.add(key)
        rows.append(row)
        native.append(value)
        physical.append(score)
    return rows, np.asarray(native), np.asarray(physical)


def nonnegative(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError('expected a nonnegative count')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', help="a score TSV, or '-' for standard input")
    parser.add_argument('--early-count', type=nonnegative, help='consensus prefix size, default is 1%% rounded up')
    args = parser.parse_args()
    try:
        source = nullcontext(sys.stdin) if args.scores == '-' else open(args.scores, newline='')
        with source as table:
            records, native, physical = read_table(table)
        count = (len(records) + 99) // 100 if args.early_count is None else args.early_count
        ordered = rank(native, physical, count)
        writer = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
        writer.writerow(('rank', *COLUMNS))
        for number, i in enumerate(ordered, 1):
            writer.writerow((number, *records[i]))
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
