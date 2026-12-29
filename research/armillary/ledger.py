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


def category(family, name, kind):
    if kind == "prediction":
        if family == "seamark" and name.startswith(("cube.", "shift.")):
            return "sensitivity"
        if family in ("hoarfrost", "hoarfrostjoint") and name.startswith("permuted."):
            return "permutation"
    return kind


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
                        kind=category(family, name, kind),
                        coefficients=budget(family, name, model)
                        if kind == "prediction"
                        else None,
                        paired={k: row[k]["paired"] for k in ("cross", "redock")},
                    )
                )
    return dict(schema=1, groups=groups, rows=entries)


def raw_geometry(root, names=()):
    """The unadjusted reference pose is Reach's top spatial vote."""
    source = load(root / "eclipse.json")
    choices = load(root / "eclipse-pred.json")
    require(
        source["predictions"] == digest(choices)
        and choices["sealed"] == digest(choices["choices"])
    )
    bands = load(root / "analysis/bounds.json")["groups"]
    rows = []

    def append(family, report):
        require(report["poses"] == source["poses"])
        for t in bands:
            require(
                report["geometry"]["vote.reach"][t]["paired"]
                == source["geometry"]["vote.reach"][t]["paired"]
            )
        for k, record in report["geometry"].items():
            kind = (
                "first"
                if k.startswith(("score.", "vote.", "likelihood."))
                else "coverage"
            )
            rows.append(
                dict(
                    study=family,
                    method=k,
                    kind=kind,
                    paired={t: record[t]["paired"] for t in bands},
                )
            )

    append("geometry", source)
    for name in names:
        extra = load(root / f"{name}.json")
        stamp = load(root / name / "manifest.json")
        require(extra["predictions"] == digest(stamp))
        append(name, extra)
    return dict(
        schema=1, groups=bands, poses=source["poses"], endpoint="geometry", rows=rows
    )


def motion_geometry(root, names=()):
    """Distance only, with the actual (already refined) Truss output as control."""
    rows = []
    groups = load(root / "analysis/bounds.json")["groups"]
    for study in ("clockwork", *names):
        book = load(root / study / "manifest.json")
        report = load(root / (study + "-stats.json"))
        require(
            book["baseline"] == "truss"
            and book["models"] == report["models"]
            and report["groups"] == groups
            and set(report["results"]) == set(book["models"])
        )
        for name, row in report["results"].items():
            pairs = {k: row[k]["paired"] for k in groups}
            if name == "truss" and study != "clockwork":
                require(
                    pairs == next(r["paired"] for r in rows if r["method"] == "truss")
                )
            rows.append(
                dict(
                    study=study,
                    method=name,
                    coefficients=book["models"][name],
                    kind="first",
                    paired=pairs,
                )
            )
    return dict(schema=1, groups=groups, endpoint="motion", rows=rows)


def pct(v):
    return round(100 * float(v), 6)


def recap(store, *, raw=False):
    """Recompute each comparison without structures, weights or case IDs."""
    control = ("geometry", "vote.reach") if raw else ("bounds", "truss")
    motion = store.get("endpoint") == "motion"
    if motion:
        require(raw)
        control = ("clockwork", "truss")
    ref = next(
        r["paired"] for r in store["rows"] if (r["study"], r["method"]) == control
    )
    require(
        len({(r["study"], r["kind"], r["method"]) for r in store["rows"]})
        == len(store["rows"])
    )
    sizes = {
        "cross": (92, 3521, 2051 if raw else 2134),
        "redock": (145, 948, 681 if raw else 706),
    }
    if motion:
        sizes = {"cross": (92, 3521, 2140), "redock": (145, 948, 708)}
    bootstrap = {}
    for task, (count, n, base) in sizes.items():
        bins = np.array(store["groups"][task])
        require(
            bins.shape == (count, 2)
            and sum(bins[:, 0]) == n
            and np.all(bins[:, 0] > 0)
            and set(bins[:, 1]) == set(range(1, 6))
            and np.array(ref[task])[:, 0].sum() == base
            and np.all(np.array(ref[task])[:, 2] == 0)
        )
        b = np.random.default_rng(17).integers(count, size=(10000, count))
        bootstrap[task] = (
            np.vstack([np.bincount(r, minlength=count) for r in b]) / count
        )
    for record in store["rows"]:
        row = {k: v for k, v in record.items() if k != "paired"}
        if row["kind"] in ("prediction", "permutation", "sensitivity") or motion:
            require(0 < row["coefficients"] <= 4096)
        passes = True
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
                groups_up=int((diff > 0).sum()),
                groups_down=int((diff < 0).sum()),
                singleton_net=int((hit - old)[n == 1].sum()),
                other_delta_pp=pct(diff[n > 1].mean()),
            )
            details.update(
                {f"fold_{k}_pp": pct(v) for k, v in enumerate(fold_effects, 1)}
            )
            if raw:
                details = {"within_2": details.pop("valid"), **details}
            elif task == "cross":
                passes = passes and rate.mean() >= 0.6725 and lo > 0
            else:
                passes = passes and rate.mean() >= 0.7027780818345601 - 0.02
            row.update({f"{task}_{k}": v for k, v in details.items()})
        if not raw:
            row["gate"] = (
                row["kind"] == "prediction"
                and row["cross_valid"] >= 2240
                and row["cross_within_1"] >= 972
                and bool(passes)
                and row["cross_folds_up"] >= 4
            )
        yield row


def write_csv(path, store):
    rows = list(recap(store, raw=store.get("endpoint") in ("geometry", "motion")))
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
    group = p.add_mutually_exclusive_group()
    group.add_argument("--geometry", action="store_true")
    group.add_argument("--motion", action="store_true")
    a = p.parse_args()
    if a.build:
        collect = (
            motion_geometry if a.motion else raw_geometry if a.geometry else gather
        )
        store = collect(a.build, a.add)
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
        store = json.load(f)
        require(a.geometry == (store.get("endpoint") == "geometry"))
        require(a.motion == (store.get("endpoint") == "motion"))
        write_csv(a.csv, store)


if __name__ == "__main__":
    run()
