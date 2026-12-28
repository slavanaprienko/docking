"""Attribute misses on purged training folds. No strata are fed to prediction."""

from pathlib import Path
import argparse
import numpy as np
from research.rapids import compare, current
from research.tributary.kit import Training, sha, load, digest, write
from research.quartz import ledger
from . import sheet, sight, faultline, census


def contrast(q, hit, groups):
    a, b = np.bincount(groups, weights=q), np.bincount(groups, weights=~q)
    both = (a >= 3) & (b >= 3)
    n = int(both.sum())
    if n < 2:
        return None
    yes = np.bincount(groups, weights=q & hit)[both] / a[both]
    no = np.bincount(groups, weights=(~q) & hit)[both] / b[both]
    d = yes - no
    return dict(groups=n, group_gap=float(d.mean()), interval=compare.interval(d))


def summary(mask, g, base, top, second, nine, raw):
    missed = mask & ~top

    def count(x):
        return int(np.sum(mask & x))

    m = np.bincount(g, weights=mask)
    w = np.bincount(g, weights=mask & top)
    rate = (w[m > 0] / m[m > 0]).mean()
    result = dict(
        cases=int(mask.sum()),
        groups=int((m > 0).sum()),
        group=float(rate),
        hits=count(top),
        second=count(second),
        nine=count(nine),
        raw=count(raw),
        misses=int(missed.sum()),
        rank=count(missed & nine),
        shortlist=count(missed & ~nine & raw),
        pool=count(missed & ~nine & ~raw),
        jade=count(base),
        gains=count(top & ~base),
        losses=count(base & ~top),
        versus_rest=contrast(mask, top, g),
    )
    if (
        result["misses"] != sum(result[k] for k in ("rank", "shortlist", "pool"))
        or result["rank"] + result["hits"] != result["nine"]
        or result["gains"] - result["losses"] != result["hits"] - result["jade"]
    ):
        raise ValueError("Incomplete attribution")
    return result


def analyze(kit, baseline, root, out):
    with Training(kit) as t:
        header = load(root / "faultline.json")
        descriptors = load(root / "faultline.private.json")
        if (
            header["source"] != sha(faultline.__file__)
            or header["data"] != t.provenance()
            or digest(descriptors) != header["rows"]
            or [r["id"] for r in descriptors] != t.ids
        ):
            raise ValueError("Different training observations")
        data, model, proof = sight.read(t, root)
        rows, base = ledger.baseline(t, baseline)
        if digest(base) != census.BASE:
            raise ValueError("Unrecognized reference")
        jade = np.array([r["evaluations"]["wick"]["hit"] for r in rows], bool)
        sizes = np.array(data["size"])
        start = np.cumsum(np.r_[0, sizes[:-1]])
        good, _, judge = sight.truth(
            t, root, model, start, sizes, np.array(data["rmsd"])
        )
        order = np.arange(len(good)) - np.repeat(start, sizes)
        top = good[start + np.asarray(data["predictions"]["mixed-duel-5"]["choice"])]
        second = np.logical_or.reduceat(good & (order < 2), start)
        nine = np.logical_or.reduceat(good, start)
        arms = {}
        raw = np.zeros(len(rows), bool)
        for arm in ("first", "reach", "folio"):
            distances, stamp = current.registered(t, root / arm)
            arms[arm] = stamp
            raw |= np.array([min(distances[i]) <= 2 for i in t.ids])
        tables = {}
        for task, (idx, groups, _) in sheet.masks(t).items():
            values = [v[idx] for v in (jade, top, second, nine, raw)]
            report = {"overall": summary(np.ones(len(idx), bool), groups, *values)}
            for source in ("inputs", "label_only"):
                report[source] = {}
                for name in descriptors[0][source]:
                    x = np.array([descriptors[i][source][name] for i in idx])
                    table = {
                        str(k): summary(x == k, groups, *values) for k in np.unique(x)
                    }
                    if sum(v["cases"] for v in table.values()) != len(idx):
                        raise ValueError("Missing cases in diagnosis")
                    report[source][name] = table
            tables[task] = report
            print(task, report["overall"], flush=True)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                method="optic/mixed-duel-5",
                features=digest(header),
                predictions=digest(proof),
                control=census.BASE,
                checks=judge,
                screens=arms,
                tasks=tables,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "baseline", "root", "out"):
        p.add_argument(key, type=Path)
    analyze(**vars(p.parse_args()))
