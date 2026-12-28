"""Attach the archived official training endpoint only after selector choices exist."""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from research.rapids import compare
from .. import sight, sheet, impact, faultline
from . import fit, measure


def methods_for(study):
    extra = ("occupancy",) if study == "dewpoint" else ()
    return ("optic", "remove", *extra, "reuse", "assign", "extended")


def recovered(covered, kept, winner, truss, jade):
    return dict(
        n=int(len(covered)),
        jade_only=int((~truss & jade).sum()),
        misses=int((~truss).sum()),
        first=int((~truss & winner).sum()),
        five=int((~truss & kept).sum()),
        nine=int((~truss & covered).sum()),
        recovered_losses=int((~truss & jade & covered).sum()),
    )


def run(kit, root, cache, predictions, out):
    if out.exists():
        raise FileExistsError(out)
    with Training(kit) as t:
        record = load(predictions)
        est = record["predictions"]
        m = load(cache / "measure.json")
        methods = methods_for(m["study"])
        if (
            record["models"] != digest(est)
            or set(est) != set(methods)
            or record["program"] != sha(fit.__file__)
            or record["measure"] != digest(m)
            or record["roster"] != digest(t.ids)
            or record["reference"]["train"] != t.provenance()
            or m["source"] != measure.program(m["study"])
        ):
            raise ValueError("Different predictions or training data")
        data, model, cert = sight.read(t, root)
        if (
            record["reference"]["poses"] != model["poses"]
            or record["reference"]["distances"] != model["distances"]
            or est["optic"]["choices"] != data["predictions"]["mixed-duel-5"]["choice"]
        ):
            raise ValueError("Changed historical controls")
        sizes = np.asarray(data["size"])
        start = np.cumsum(np.r_[0, sizes[:-1]])
        indices = {k: np.asarray(est[k]["choices"]) for k in methods}
        for k, take in indices.items():
            if (
                len(take) != len(t.ids)
                or (take < 0).any()
                or (take >= np.minimum(sizes, 5)).any()
                or len(est[k]["folds"]) != 5
            ):
                raise ValueError("Invalid choice")
        valid, strict, physical = sight.truth(
            t, root, model, start, sizes, np.array(data["rmsd"])
        )
        hit = {key: valid[start + j] for key, j in indices.items()}
        one = {key: strict[start + j] for key, j in indices.items()}
        order = np.arange(len(valid)) - np.repeat(start, sizes)
        five = np.logical_or.reduceat(valid & (order < 5), start)
        nine = np.logical_or.reduceat(valid, start)
        approval = load(root / "decision.json")
        if digest(approval) != digest(
            load(Path(__file__).parents[1] / "evidence/decision.json")
        ):
            raise ValueError("Different Truss protocol")

        def control(stage, key, stamp):
            rows, _ = compare.checked(t, root / stage, None, expected=stamp)
            if [r["id"] for r in rows] != t.ids:
                raise ValueError("Control case order")
            return np.array([r["evaluations"][key]["hit"] for r in rows], bool)

        truss = control("truss-pb", "truss", approval["scores"]["truss"]["score"])
        jade = control("paired-pb", "wick", approval["control"])
        raw = load(root / "faultline.json")
        desc = load(root / "faultline.private.json")
        if (
            raw["rows"] != digest(desc)
            or raw["data"] != t.provenance()
            or raw["source"] != sha(faultline.__file__)
            or [row["id"] for row in desc] != t.ids
        ):
            raise ValueError("Wrong training descriptors")
        masks = {
            "all": np.ones(len(truss), bool),
            "small": np.array([d["inputs"]["heavy"] == 0 for d in desc]),
            "positive": np.array([d["inputs"]["charge"] > 0 for d in desc]),
            "flexible": np.array([d["inputs"]["rotors"] >= 3 for d in desc]),
            "ring": np.array([d["inputs"]["large_ring"] for d in desc]),
            "displaced": np.array([d["label_only"]["displaced"] >= 3 for d in desc]),
            "exposed": np.array([d["label_only"]["exposed"] == 2 for d in desc]),
        }
        groups = sheet.masks(t)
        results = {}
        for task, (idx, g, fold) in groups.items():
            splits = {}
            for subset, mask in masks.items():
                ids = idx[mask[idx]]
                if not len(ids):
                    continue
                ix = g[mask[idx]]
                selected = indices["optic"][ids]
                base = hit["optic"][ids]
                stats = {}
                for k in methods:
                    improve = impact.contrasts(base, hit[k][ids], ix)
                    stats[k] = dict(
                        **improve,
                        within_1=int(one[k][ids].sum()),
                        changed=int((selected != indices[k][ids]).sum()),
                    )
                splits[subset] = dict(
                    coverage=recovered(
                        nine[ids], five[ids], base, truss[ids], jade[ids]
                    ),
                    methods=stats,
                    primary_vs_reuse=impact.contrasts(
                        hit["reuse"][ids], hit["assign"][ids], ix
                    ),
                )

            def count(a):
                return np.bincount(g, weights=a[idx]).astype(int)

            rows = [fold, np.bincount(g)]
            for key in methods:
                rows.extend(
                    [
                        count(hit[key]),
                        count(one[key]),
                        count(hit[key] & ~hit["optic"]),
                        count(hit["optic"] & ~hit[key]),
                    ]
                )
            result = {
                k: sheet.stats(groups, hit["optic"], hit[k], one[k])[task]["folds"]
                for k in methods
            }
            results[task] = dict(
                parts=splits, folds=result, counts=np.column_stack(rows).tolist()
            )
            for k, d in splits["all"]["methods"].items():
                print(
                    task,
                    k,
                    d["after"],
                    round(d["group"] * 100, 3),
                    d["gains"],
                    d["losses"],
                    d["interval"],
                )
            print(task, "coverage", splits["all"]["coverage"])
        public = dict(
            role="train",
            commitments=dict(
                models=record["models"],
                plan=m["source"]["plan"],
                upstream=cert["models"],
                assessment=digest(physical),
                truss=digest(approval),
                strata=digest(raw),
                fitting=record["program"],
                program=sha(__file__),
            ),
            features=m,
            counts_columns=[
                "fold",
                "n",
                *[
                    f"{k}.{s}"
                    for k in methods
                    for s in ("hit", "within_1", "gain", "loss")
                ],
            ],
            methods=list(methods),
            parameters={k: est[k]["count"] for k in methods},
            tasks=results,
        )
        write(out, public)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "cache", "predictions", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
