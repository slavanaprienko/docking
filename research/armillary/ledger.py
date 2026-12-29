"""Publish only anonymous paired group counts and an auditable development ledger."""

from pathlib import Path
import argparse
import csv
import gzip
import json

import numpy as np
from research.tributary.kit import digest, load


def require(ok):
    if not ok:
        raise ValueError("Inconsistent study counts")


def budget(family, name, model):
    if family == "bounds":
        return {"truss": 999, "jade": 679, "surface": 915, "optic": 999}.get(name)
    if family == "pilot":
        return model[name]["fitted"]
    if family == "crossbeam":
        tag, key = name.split(".", 1)
        return model[key]["pair_budget" if tag == "pair" else "transfer_budget"]
    if family in ("compass", "sidereal"):
        key, tag = name.rsplit(".", 1)
        return model[key]["two" if tag == "two" else "three"]
    if family == "bezel" and name in ("truss", "reach", "six", "focus"):
        return 999 if name == "truss" else 915
    return model[name]["count"]


def gather(root, names):
    entries = []
    original = load(root / "analysis/bounds.json")
    groups = original["groups"]
    for family in ["bounds", "pilot", "crossbeam", "compass", "sidereal", *names]:
        results = load(root / f"analysis/{family}.json")
        require(results["groups"] == groups)
        metrics = results.get("results", results.get("fixed"))
        model = {}
        if family != "bounds":
            choices = load(root / f"{family}.json")
            require(
                digest(choices) == results.get("bundle", results.get("input"))
                and digest(choices["choices"]) == choices["predictions"]
                and set(choices["choices"]) == set(metrics)
            )
            model = choices["models"]
        for kind, records in [
            ("prediction", metrics),
            ("coverage", results.get("ceilings", {})),
        ]:
            for name, row in records.items():
                entries.append(
                    dict(
                        study=family,
                        method=name,
                        kind=kind,
                        coefficients=budget(family, name, model)
                        if kind == "prediction"
                        else None,
                        paired={k: row[k]["paired"] for k in ("cross", "redock")},
                    )
                )
    return dict(schema=1, groups=groups, rows=entries)


def pct(v):
    return round(100 * float(v), 6)


def recap(store):
    """Recompute the complete comparison without molecules, fitted weights or case IDs."""
    ref = next(
        r["paired"]
        for r in store["rows"]
        if r["study"] == "bounds" and r["method"] == "truss"
    )
    require(
        len({(r["study"], r["kind"], r["method"]) for r in store["rows"]})
        == len(store["rows"])
    )
    sizes = {"cross": (92, 3521, 2134), "redock": (145, 948, 706)}
    bootstrap = {}
    for task, (count, n, base) in sizes.items():
        bins = np.array(store["groups"][task])
        require(
            bins.shape == (count, 2)
            and sum(bins[:, 0]) == n
            and np.array(ref[task])[:, 0].sum() == base
        )
        b = np.random.default_rng(17).integers(count, size=(10000, count))
        bootstrap[task] = (
            np.vstack([np.bincount(r, minlength=count) for r in b]) / count
        )
    for record in store["rows"]:
        row = {k: v for k, v in record.items() if k != "paired"}
        if row["kind"] == "prediction":
            require(0 < row["coefficients"] <= 4096)
        for task in sizes:
            n, fold = np.array(store["groups"][task]).T
            old = np.array(ref[task])[:, 0]
            hit, tight, gain = np.array(record["paired"][task]).T
            loss = old + gain - hit
            require(
                np.all(
                    (hit <= n)
                    & (tight <= hit)
                    & (tight >= 0)
                    & (gain >= 0)
                    & (gain <= hit)
                    & (loss >= 0)
                    & (loss <= old)
                    & (gain <= n - old)
                )
            )
            rate = hit / n
            diff = (hit - old) / n
            avg = np.mean(diff)
            lo, hi = np.quantile(bootstrap[task] @ diff, [0.025, 0.975])
            ci0, ci1 = np.quantile(bootstrap[task] @ rate, [0.025, 0.975])
            fold_effects = [diff[fold == k].mean() for k in range(1, 6)]
            details = dict(
                valid=int(sum(hit)),
                within_1=int(sum(tight)),
                group_pct=pct(rate.mean()),
                low=pct(ci0),
                high=pct(ci1),
                gain=int(sum(gain)),
                loss=int(sum(loss)),
                delta_pp=pct(avg),
                delta_low=pct(lo),
                delta_high=pct(hi),
                folds_up=sum(int(v > 0) for v in fold_effects),
            )
            details.update(
                {f"fold_{k}_pp": pct(v) for k, v in enumerate(fold_effects, 1)}
            )
            row.update({f"{task}_{k}": v for k, v in details.items()})
        yield row


def write_csv(path, store):
    rows = list(recap(store))
    with path.open("x", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "anonymous comparisons")


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--add", nargs="+", default=[])
    a = p.parse_args()
    if a.build:
        store = gather(a.build, a.add)
        with a.evidence.open("xb") as stream:
            stream.write(
                gzip.compress(
                    json.dumps(
                        store, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode(),
                    mtime=0,
                )
            )
    with gzip.open(a.evidence, "rt") as f:
        write_csv(a.csv, json.load(f))


if __name__ == "__main__":
    run()
