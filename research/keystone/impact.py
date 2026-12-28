"""Paired component comparisons and descriptive strata on the training folds.

Post-prediction geometric strata never enter an inference or selection rule.
The columns follow the sequence of changes to the box-only pipeline. Effects
are conditional on that sequence. Also compare two removals on six searches.
"""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, load, write, digest, sha
from research.rapids import compare
from research.quartz import ledger
from . import sheet, sight, census, faultline

STAGES = (
    ("jade", None, "wick"),
    ("folio", "concert", "folio-plus"),
    ("surface", "dovetail", "strong"),
    ("optic", None, "mixed-duel-5"),
    ("crown", "crown", "surface-six-mixed"),
    ("paired", "graft", "brace"),
    ("large", "graft", "brace-mixed"),
    ("truss", "truss", "truss"),
)
EDGES = (
    ("jade", "folio"),
    ("folio", "surface"),
    ("surface", "optic"),
    ("optic", "crown"),
    ("crown", "truss"),
    ("paired", "truss"),
    ("jade", "truss"),
    ("optic", "truss"),
)


def contrasts(a, b, g):
    if not (len(a) == len(b) == len(g) > 0 and a.dtype == b.dtype == bool):
        raise ValueError("Different result arrays")
    n = np.bincount(g)
    yes = np.bincount(g, weights=b)[n > 0] / n[n > 0]
    no = np.bincount(g, weights=a)[n > 0] / n[n > 0]
    delta = yes - no
    leave = (
        ((len(delta) * delta.mean() - delta) / (len(delta) - 1))
        if len(delta) > 1
        else None
    )
    return dict(
        cases=len(a),
        groups=len(delta),
        before=int(a.sum()),
        after=int(b.sum()),
        gains=int((~a & b).sum()),
        losses=int((a & ~b).sum()),
        up=int((delta > 0).sum()),
        down=int((delta < 0).sum()),
        base_group=float(no.mean()),
        group=float(yes.mean()),
        difference=float(delta.mean()),
        interval=compare.interval(delta) if len(delta) > 1 else None,
        min_leave_one=float(leave.min()) if leave is not None else None,
        max_leave_one=float(leave.max()) if leave is not None else None,
    )


def inputs(t, baseline, root):
    header = load(root / "faultline.json")
    desc = load(root / "faultline.private.json")
    if (
        header["source"] != sha(faultline.__file__)
        or header["data"] != t.provenance()
        or digest(desc) != header["rows"]
        or [r["id"] for r in desc] != t.ids
    ):
        raise ValueError("Wrong set of observations")
    predictions, model, proof = sight.read(t, root)
    size = np.array(predictions["size"])
    start = np.cumsum(np.r_[0, size[:-1]])
    good, _, judge = sight.truth(
        t, root, model, start, size, np.array(predictions["rmsd"])
    )
    info = {"optic": digest(proof), "truth": judge, "strata": digest(header)}
    tables = {}
    stores = {}
    for name, stage, method in STAGES:
        if name == "optic":
            tables[name] = good[
                start + np.asarray(predictions["predictions"][method]["choice"])
            ]
            continue
        if stage not in stores:
            rows, stamp = (
                ledger.baseline(t, baseline)
                if name == "jade"
                else compare.checked(t, root / (stage + "-pb"), root / stage)
            )
            if [r["id"] for r in rows] != t.ids or (
                name == "jade" and digest(stamp) != census.BASE
            ):
                raise ValueError("Unmatched control")
            info[stage or name] = digest(stamp)
            stores[stage] = rows
        tables[name] = np.array(
            [r["evaluations"][method]["hit"] for r in stores[stage]], bool
        )
    if not np.array_equal(tables["large"], tables["truss"]):
        raise ValueError("Different outcomes for the compact equation")
    return desc, tables, info


def run(kit, baseline, root, out):
    with Training(kit) as t:
        records, tables, info = inputs(t, baseline, root)
        tasks = {}
        for label, (idx, g, fold) in sheet.masks(t).items():
            v = {k: b[idx] for k, b in tables.items()}
            changes = {a + "-" + b: contrasts(v[a], v[b], g) for a, b in EDGES}
            checks = {field: {} for field in ("inputs", "label_only")}
            for field, entries in checks.items():
                for descriptor in records[0][field]:
                    keys = np.array([records[j][field][descriptor] for j in idx])
                    group = {}
                    for k in np.unique(keys):
                        ok = keys == k
                        group[str(k)] = {
                            a: contrasts(v[a][ok], v["truss"][ok], g[ok])
                            for a in ("jade", "crown")
                        }
                    if sum(z["jade"]["cases"] for z in group.values()) != len(idx):
                        raise ValueError("Missing stratum")
                    entries[descriptor] = group
            # Counts for recomputing the paired component effects.
            names = list(v)

            def count(values):
                return np.bincount(g, weights=values).astype(int)

            groups = np.column_stack(
                [
                    fold,
                    np.bincount(g),
                    *(count(v[k]) for k in names),
                    *(count(v[b] & ~v[a]) for a, b in EDGES),
                ]
            )
            tasks[label] = dict(
                components=changes,
                diagnostic=checks,
                columns=["fold", "n", *names, *("gain." + k for k in changes)],
                groups=groups.tolist(),
            )
            for key, x in changes.items():
                print(
                    label,
                    key,
                    x["before"],
                    x["after"],
                    x["gains"],
                    x["losses"],
                    round(100 * x["difference"], 2),
                    np.round(100 * np.array(x["interval"]), 2),
                )
        write(
            out,
            dict(
                training=t.provenance(),
                source=sha(__file__),
                evidence=info,
                tasks=tasks,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "baseline", "root", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
