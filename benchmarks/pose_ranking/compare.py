"""Compare paired pose recovery outcomes by resampling whole receptor groups."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


class PairedGroups:
    """Use the same group draws for every paired contrast within one cohort."""

    def __init__(self, groups, draws=10_000, seed=6206):
        if not len(groups) or draws < 1 or np.asarray(groups).ndim != 1:
            raise ValueError("Expected at least one group and one bootstrap draw")
        labels, self.index, self.sizes = np.unique(groups, return_inverse=True, return_counts=True)
        self.n = len(groups)
        self.ngroups = len(labels)
        # Each row is a multinomial count vector. Make the random draws in
        # chunks so the temporary index table stays smaller than the result.
        rng = np.random.default_rng(seed)
        self.counts = np.zeros((draws, self.ngroups), dtype=float)
        for start in range(0, draws, 128):
            block = self.counts[start:start + 128]
            ids = rng.integers(0, self.ngroups, size=block.shape)
            np.add.at(block, (np.arange(len(block))[:, None], ids), 1)
        self.denominators = self.counts @ self.sizes

    def compare(self, method, baseline):
        x, y = np.asarray(method), np.asarray(baseline)
        if any(v.shape != (self.n,) or not np.isin(v, [0, 1]).all() for v in (x, y)):
            raise ValueError("Expected one binary outcome per case for each method")
        delta = x.astype(int) - y.astype(int)
        per_group = np.bincount(self.index, weights=delta)
        rates = per_group / self.sizes
        mean_rate = np.bincount(self.index, weights=x) / self.sizes
        complex_draws = (self.counts @ per_group) / self.denominators
        group_draws = (self.counts @ rates) / self.ngroups
        return {
            "n": self.n, "groups": self.ngroups,
            "n_success": int(x.sum()), "base": int(y.sum()),
            "win": int((delta > 0).sum()), "loss": int((delta < 0).sum()),
            "group_win": int((per_group > 0).sum()), "group_loss": int((per_group < 0).sum()),
            "delta": float(delta.mean()), "delta95": np.quantile(complex_draws, [.025, .975]).tolist(),
            "macro": float(mean_rate.mean()), "macro_base": float((mean_rate - rates).mean()),
            "macro_delta": float(rates.mean()), "macro_delta95": np.quantile(group_draws, [.025, .975]).tolist(),
        }


def read_panel(stream):
    """Read case,group,arm,first,top9 rows. Require explicit zeroes for failures."""
    table, groups = {}, {}
    for row in csv.DictReader(stream):
        case, group, arm = (row[name] for name in ("case", "group", "arm"))
        if not all(name and name.strip() == name for name in (case, group, arm)):
            raise ValueError("Expected nonempty identifiers without surrounding whitespace")
        if groups.setdefault(case, group) != group:
            raise ValueError(f"Inconsistent group for {case}")
        record = table.setdefault(arm, {})
        if case in record:
            raise ValueError(f"Repeated case {case} for {arm}")
        values = (row["first"], row["top9"])
        if values not in (("0", "0"), ("0", "1"), ("1", "1")):
            raise ValueError(f"Invalid first/top9 for {case}, {arm}")
        record[case] = tuple(map(int, values))
    if len(table) < 2 or any(record.keys() != groups.keys() for record in table.values()):
        raise ValueError("Need at least two arms with identical case sets")
    cases = sorted(groups)
    return [groups[k] for k in cases], {
        arm: np.array([record[k] for k in cases]) for arm, record in table.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="CSV with case,group,arm,first,top9 columns")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=6206)
    args = parser.parse_args()
    with args.panel.open(encoding="utf-8", newline="") as stream:
        groups, table = read_panel(stream)
    if args.baseline not in table:
        parser.error(f"Unknown baseline {args.baseline}")
    estimator = PairedGroups(groups, args.draws, args.seed)
    baseline = table[args.baseline]
    report = {
        "sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "seed": args.seed, "draws": args.draws, "baseline": args.baseline,
        "methods": {
            name: {tag: estimator.compare(rows[:, i], baseline[:, i])
                   for i, tag in enumerate(("first", "top9"))}
            for name, rows in sorted(table.items()) if name != args.baseline
        },
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
