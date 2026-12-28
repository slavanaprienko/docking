"""Build an auditable training ledger with distinct distance and joint endpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import numpy as np

from research.tributary.kit import Training, load, digest, sha, write
from research.rapids import compare
from research.quartz import ledger, verify
from . import census, vault

SELECTORS = ("contact", "wren", "beacon", "tissue", "lagoon-study")


def masks(t):
    task = {i: r["task"] for i, r in t.data.rows.items()}
    group = {i: r["group"] for i, r in t.data.rows.items()}
    fold = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
    result = {}
    for label in ("cross", "redock"):
        first = {}
        for i in t.ids:
            g = group[i]
            if task[i] == label and first.setdefault(g, fold[i]) != fold[i]:
                raise ValueError("Protein group straddles folds")
        idx = np.flatnonzero([task[i] == label for i in t.ids])
        _, ix = np.unique([group[t.ids[i]] for i in idx], return_inverse=True)
        result[label] = (idx, ix, np.array([first[g] for g in sorted(first)]))
    return result


def stats(cohort, base, hit, strict):
    hit = np.asarray(hit, bool)
    strict = np.asarray(strict, bool)
    if hit.shape != base.shape or strict.shape != base.shape or np.any(strict & ~hit):
        raise ValueError("Wrong hit table")
    report = {}
    for task, (idx, g, fold) in cohort.items():

        def count(x):
            return np.bincount(g, weights=x[idx]).astype(int)

        n = np.bincount(g)
        ref = count(base)
        yes = count(hit)
        gain = count(hit & ~base)
        losses = count(base & ~hit)
        one = count(strict)
        shift = (yes - ref) / n
        report[task] = dict(
            hits=int(yes.sum()),
            cases=int(n.sum()),
            within_1=int(one.sum()),
            group=float(np.mean(yes / n)),
            groups=len(n),
            interval=compare.interval(yes / n),
            versus_jade=dict(
                gains=int(gain.sum()),
                losses=int(losses.sum()),
                groups_up=int(np.sum(shift > 0)),
                groups_down=int(np.sum(shift < 0)),
                group_difference=float(np.mean(shift)),
                interval=compare.interval(shift),
            ),
            folds=[
                dict(
                    fold=k,
                    delta=float(np.mean(shift[fold == k])),
                    net=int((yes - ref)[fold == k].sum()),
                )
                for k in range(1, 6)
            ],
            paired=np.column_stack((yes, one, gain)).tolist(),
        )
    return report


def check(stats, prior):
    for task, r in stats.items():
        p = prior[task]
        for k in ("cases", "hits", "group", "within_1", "interval"):
            verify.close(r[k], p[k])
        for k, v in r["versus_jade"].items():
            verify.close(v, p["versus_jade"][k])


def selectors(t, root, base_folder, cohort, base):
    meta = load(base_folder / "jasper/manifest.json")
    _, judged = vault.outcomes(t, base_folder, meta)
    for label in SELECTORS:
        m = load(root / (label + ".json"))
        orig = load(root / (label + ".private.json"))
        if (
            m["inputs"]["train"] != t.provenance()
            or m["inputs"]["poses"] != vault.POSES
            or m["inputs"]["distances"] != vault.DISTANCES
            or m["inputs"]["checks"] != vault.CHECKS
            or orig["training"] != t.provenance()
            or m["trials"] != digest(orig)
            or set(m["ratings"]) != {"jade", *orig["models"]}
        ):
            raise ValueError("Wrong selector results")
        for name, member in orig["models"].items():
            if m["results"][name] != digest(member):
                raise ValueError("Different selector")
            choices = member["choice"]
            hit = []
            for i, index in zip(t.ids, choices, strict=True):
                v = judged[i]["hits"]
                if type(index) is not int or index < 0 or index >= len(v):
                    raise ValueError("Unknown selected pose")
                hit.append(v[index])
            metric = m["ratings"][name]
            # The earlier study already contains the paired, per-group strict
            # counts. Check that the current physical hit vector is identical.
            report = stats(cohort, base, hit, np.zeros(len(hit), bool))
            for task, u in report.items():
                old = np.array(metric[task]["counts"])
                if (
                    not np.array_equal(old[:, 2], np.asarray(u["paired"])[:, 0])
                    or np.any(old[:, 3] > old[:, 2])
                    or np.any(old[:, 3] < 0)
                ):
                    raise ValueError("Inconsistent strict endpoint")
                u["within_1"] = int(old[:, 3].sum())
                for a, n in zip(u["paired"], old[:, 3], strict=True):
                    a[1] = int(n)
            check(report, metric)
            yield label, name, metric["parameters"], "joint", report, digest(m)


def build(kit, baseline, root, out, screens, physical, orientations=()):
    with Training(kit) as t:
        rows, prior = ledger.baseline(t, baseline)
        if digest(prior) != census.BASE:
            raise ValueError("Changed Jade")
        base = {i: r["evaluations"]["wick"] for i, r in zip(t.ids, rows, strict=True)}
        cohort = masks(t)
        refs = {
            k: np.array([base[i][v] for i in t.ids], bool)
            for k, v in (("joint", "hit"), ("distance", "geometry"))
        }
        ref1 = {
            k: ref
            & np.array(
                [base[i]["rmsd"] is not None and base[i]["rmsd"] <= 1 for i in t.ids]
            )
            for k, ref in refs.items()
        }
        groups = {}
        for task, (idx, g, f) in cohort.items():

            def count(v):
                return np.bincount(g, weights=v[idx]).astype(int)

            groups[task] = np.column_stack(
                (
                    f,
                    np.bincount(g),
                    count(refs["distance"]),
                    count(ref1["distance"]),
                    count(refs["joint"]),
                    count(ref1["joint"]),
                )
            ).tolist()
        results = []

        def add(stage, name, n, metric, stat, stamp):
            if not 0 < n <= 2000:
                raise ValueError("Coefficient count outside budget")
            results.append(
                dict(
                    stage=stage,
                    method=name,
                    parameters=n,
                    metric=metric,
                    **stat,
                    proof=stamp,
                    qualifies=bool(metric == "joint" and verify.qualify(stat)),
                )
            )

        for kind, reference in refs.items():
            add(
                "baseline",
                "jade",
                679,
                kind,
                stats(cohort, reference, reference, ref1[kind]),
                census.BASE,
            )
        for trial in selectors(t, root, baseline, cohort, refs["joint"]):
            add(*trial)
        print("Assessed", len(results), "reference and selector rows", flush=True)
        for stage in screens:
            meta, records, d = census.geometry(t, root / stage)
            for k, name in enumerate(meta["names"]):
                info = stats(cohort, refs["distance"], d[:, k] <= 2.0, d[:, k] <= 1.0)
                for task, s in info.items():
                    raw = records["metrics"][name]["geometry"][task]
                    verify.close(
                        [s["group"], s["hits"], s["within_1"]],
                        [raw["2"]["group"], raw["2"]["hits"], raw["1"]["hits"]],
                    )
                add(
                    stage,
                    name,
                    census.parameters(stage, name, meta, root),
                    "distance",
                    info,
                    digest(records),
                )
        for stage in physical:
            entries, h = census.collect(
                t, root, stage, dict(zip(t.ids, refs["joint"].tolist(), strict=True))
            )
            for key, record in entries["results"].items():
                info = stats(
                    cohort,
                    refs["joint"],
                    [h[key][i] for i in t.ids],
                    [h[key + ".strict"][i] for i in t.ids],
                )
                check(info, record)
                add(stage, key, record["parameters"], "joint", info, entries["score"])
        if orientations:
            from . import sight

            for measure in orientations:
                if measure not in ("optic", "parallax"):
                    raise ValueError("Unknown orientation assessment")
                with TemporaryDirectory() as folder:
                    path = Path(folder) / "verified.json"
                    sight.report(
                        kit, baseline, root, path, stability=measure == "parallax"
                    )
                    proof = load(path)
                for key, value in proof["results"].items():
                    info = {label: value[label] for label in cohort}
                    add(measure, key, value["parameters"], "joint", info, digest(proof))
        if len({(r["stage"], r["method"], r["metric"]) for r in results}) != len(
            results
        ):
            raise ValueError("Repeated result in ledger")
        print("Verified", len(results), "rows", flush=True)
        write(
            out,
            dict(
                training=t.provenance(),
                source=sha(__file__),
                base=census.BASE,
                bootstrap=dict(
                    seed=17, draws=10000, unit="protein group", selection_adjusted=False
                ),
                group_columns=[
                    "fold",
                    "n",
                    "distance",
                    "strict_distance",
                    "joint",
                    "strict_joint",
                ],
                groups=groups,
                paired_columns=["hits", "strict", "gained"],
                results=results,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "baseline", "root", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--screens", nargs="*", default=[])
    p.add_argument("--physical", nargs="*", default=[])
    p.add_argument("--orientations", nargs="*", default=[])
    build(**vars(p.parse_args()))
