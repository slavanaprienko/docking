"""Evaluate sealed Optic predictions against the complete Dovetail joint endpoint.

Attach the original score, all prior substitutions and every previously
unchecked alternative within 2.001 Å. Omitted poses cannot pass the distance
criterion. This is a training-only diagnostic, never a release evaluation.
"""

import argparse
from pathlib import Path

import numpy as np

from research.quartz import ledger, verify
from research.rapids import physical, delta
from research.tributary.kit import Training, digest, load, sha, write
from . import bank, beacon, braid, census, choose, optic, sheet, splice


def read(t, root):
    data = load(root / "optic/outer.private.json")
    proof = load(root / "optic/manifest.json")
    model = load(root / "optic/fits.json")
    meta, _ = delta.records(t, root / "tandem")
    target, _ = delta.records(t, root / "tandem/channel")
    if (
        proof["data"] != t.provenance()
        or proof["models"] != digest(model)
        or data["models"] != proof["models"]
        or proof["predictions"] != digest(data)
        or model["optic"] != sha(optic.__file__)
        or model["source"] != sha(braid.__file__)
        or model["fit"] != sha(choose.__file__)
        or model["train"] != t.provenance()
        or model["probability"] != sha(beacon.__file__)
        or model["poses"] != digest(meta)
        or model["distances"] != digest(target)
        or target["pool"] != digest(meta)
        or set(data["predictions"]) != set(model["models"])
    ):
        raise ValueError("Changed sealed predictions or list")
    return data, model, proof


def combine(d, verdicts):
    if any(k not in {str(j) for j in range(len(d))} for k in verdicts):
        raise ValueError("Foreign orientation")
    hit = np.zeros(len(d), bool)
    strict = hit.copy()
    for j, n in enumerate(d):
        score = verdicts.get(str(j))
        if score is None:
            if n <= 2.001 or j == 0:
                raise ValueError("Potential hit was not checked")
            continue
        v = score["rmsd"]
        if (
            v is None
            or not np.isfinite(v)
            or v < 0
            or bool(v <= 2) != bool(n <= 2)
            or score["geometry"] != bool(n <= 2)
            or score["hit"] != bool(v <= 2 and not score["failed"])
        ):
            raise ValueError("Distance and physical endpoints disagree")
        hit[j] = score["hit"]
        strict[j] = hit[j] and v <= 1.0
    return hit, strict


def truth(t, root, model, start, size, d):
    prior, proof = splice.checked(t, root)
    earlier = load(root / "splice.private.json")
    cert = load(root / "bank.json")
    add = load(root / "bank.private.json")
    if (
        cert["data"] != t.provenance()
        or cert["source"] != sha(bank.__file__)
        or cert["judge"] != sha(physical.__file__)
        or cert["input"] != model["poses"]
        or cert["targets"] != model["distances"]
        or cert["prior"] != proof["certificate"]
        or cert["scores"] != digest(add)
        or cert["checks"] != sum(len(r["evaluations"]) for r in add)
        or cert["reused"] != sum(len(r["evaluations"]) for r in earlier)
    ):
        raise ValueError("Broken assessment chain")
    stores = [{r["id"]: r["evaluations"] for r in values} for values in (earlier, add)]
    if len(stores[0]) != len(earlier) or len(stores[1]) != len(add):
        raise ValueError("Duplicate evaluations")
    joint = np.zeros(len(d), bool)
    strict = joint.copy()
    for key, row, idx, n in zip(t.ids, prior, start, size, strict=True):
        if key != row["id"]:
            raise ValueError("Different case order")
        v = {"0": row["evaluations"]["strong"]}
        for store in stores:
            e = store.pop(key, {})
            if set(v) & set(e):
                raise ValueError("Repeated or overwritten scores")
            v.update(e)
        s = slice(idx, idx + n)
        joint[s], strict[s] = combine(d[s], v)
    if any(stores):
        raise ValueError("Unknown cases")
    return (
        joint,
        strict,
        dict(source=sha(__file__), prior=digest(proof), bank=digest(cert)),
    )


def report(kit, baseline, root, out, stability=False):
    with Training(kit) as t:
        data, model, proof = read(t, root)
        if stability:
            from . import parallax

            data, model, proof = parallax.sealed(t, root, data, model, proof)
        prior, base_proof = ledger.baseline(t, baseline)
        if digest(base_proof) != census.BASE:
            raise ValueError("Wrong Jade baseline")
        base = np.array([r["evaluations"]["wick"]["hit"] for r in prior], bool)
        cohort = sheet.masks(t)
        size = np.array(data["size"], int)
        d = np.array(data["rmsd"])
        if (
            size.shape != (len(t.ids),)
            or size.min() < 1
            or size.max() > 9
            or size.sum() != len(d)
            or not np.isfinite(d).all()
            or d.min() < 0
        ):
            raise ValueError("Malformed orientation table")
        start = np.cumsum(np.r_[0, size[:-1]])
        owner = np.repeat(np.arange(len(size)), size)
        seq = np.arange(len(d)) - start[owner]
        hit, strict, checks = truth(t, root, model, start, size, d)
        ceiling = {}
        for limit in (1, 2, 3, 5, 9):

            def any_in(v):
                return np.logical_or.reduceat(v & (seq < limit), start)

            ceiling[str(limit)] = sheet.stats(cohort, base, any_in(hit), any_in(strict))
        results = {}
        for key, r in data["predictions"].items():
            choice = np.array(r["choice"])
            if (
                choice.shape != size.shape
                or choice.dtype.kind not in "iu"
                or (choice >= size).any()
                or (choice < 0).any()
            ):
                raise ValueError("Invalid pose choice")
            idx = start + choice
            stat = sheet.stats(cohort, base, hit[idx], strict[idx])
            calibration = {}
            if "prob" in r:
                q, ref = np.array(r["prob"]), np.array(r["prior"])
                for label, (take, _, _) in cohort.items():
                    calibration[label] = {}
                    for kind, u in (
                        ("all", np.flatnonzero(np.isin(owner, take))),
                        ("selected", idx[take]),
                        ("original", start[take]),
                    ):
                        calibration[label][kind] = beacon.reliability(
                            q[u], hit[u], ref[owner[u]]
                        )
            results[key] = dict(
                **stat,
                parameters=model["models"][key]["parameters"],
                calibration=calibration,
                qualifies=bool(verify.qualify(stat)),
            )
        print("Joint coverage", [(k, v["cross"]["hits"]) for k, v in ceiling.items()])
        for k, v in sorted(results.items(), key=lambda v: -v[1]["cross"]["group"]):
            r = v["cross"]
            print(
                k,
                v["parameters"],
                r["hits"],
                round(100 * r["group"], 3),
                r["within_1"],
                v["qualifies"],
            )
        write(
            out,
            dict(
                data=t.provenance(),
                baseline=census.BASE,
                inputs=digest(proof),
                physical=checks,
                coverage=ceiling,
                results=results,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "baseline", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--stability", action="store_true")
    report(**vars(p.parse_args()))
