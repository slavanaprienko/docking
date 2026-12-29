"""Attach the exact training endpoint to frozen choices, never to a fitting table."""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from research.rapids import compare
from research.keystone import sheet, sight, vault
from .samples import STUDY, read, require


def assemble(t, s, jade, root):
    info = load(jade / "jasper/manifest.json")
    targets, evidence = vault.outcomes(t, jade, info)
    data, model, cert = sight.read(t, root)
    size = np.array(data["size"])
    start = np.cumsum(np.r_[0, size[:-1]])
    held = s.row[s.check]
    require(
        digest(cert) == s.certificate["optic"]
        and model["poses"] == s.certificate["controls"][0]
        and digest(info) == s.certificate["controls"][1],
        "New pose table",
    )
    require(np.array_equal((held[:, :9] >= 0).sum(1), size), "Wrong three-search sizes")
    mask, one, prior = sight.truth(t, root, model, start, size, np.array(data["rmsd"]))
    joint = np.zeros(held.shape, bool)
    strict = np.zeros_like(joint)
    joint[:, :9][held[:, :9] >= 0] = mask
    strict[:, :9][held[:, :9] >= 0] = one
    # The Jasper labels were produced on only the check block. Validate
    # the exact nesting and check distances against the original archive.
    b = vault.assemble(t, jade)
    valid = b.joint
    require(
        np.array_equal((held[:, 9:18] >= 0).sum(1), b.size[b.held]),
        "Wrong two-search sizes",
    )
    joint[:, 9:18][held[:, 9:18] >= 0] = valid
    strict[:, 9:18][held[:, 9:18] >= 0] = b.strict
    del b
    approved = load(STUDY / "decision.json")
    controls = {}
    for name, stage, key, stamp in (
        ("truss", "truss-pb", "truss", approved["scores"]["truss"]["score"]),
        ("jade", "paired-pb", "wick", approved["control"]),
    ):
        rows, p = compare.checked(t, root / stage, None, expected=stamp)
        out = [r["evaluations"][key] for r in rows]
        controls[name] = stamp
        j = np.array([v["hit"] for v in out])
        a = np.array([v["hit"] and v["rmsd"] <= 1 for v in out])
        if name == "jade":
            require(
                np.array_equal(joint[:, 9], j) and np.array_equal(strict[:, 9], a),
                "Jade is not the first two-search option",
            )
        else:
            require(
                p["input"] == s.certificate["controls"][2], "Wrong Truss coordinates"
            )
            joint[:, 18], strict[:, 18] = j, a
    require(
        not np.any(strict & ~joint) and not np.any(joint & (held < 0)),
        "Inconsistent endpoints",
    )
    return joint, strict, dict(controls=controls, surface=prior, jade=vault.CHECKS)


def assess(t, base, ones, pred):
    require(
        base.shape == ones.shape == (len(t.ids), 19),
        "Expected two lists and one first pose",
    )
    masks = sheet.masks(t)
    rows = {}
    for name, (h, q) in pred.items():
        result = sheet.stats(masks, base[:, 18], h, q)
        for task, r in result.items():
            z = r["against_truss"] = r.pop("versus_jade")
            z["folds_up"] = sum(v["delta"] > 0 for v in r["folds"])
        rows[name] = result
    return rows


def describe(rows):
    print(
        "name                  cross mean% hits 1A  gain loss delta [95% interval] folds  redock mean% hits"
    )
    for name, result in rows.items():
        a, b = result["cross"], result["redock"]
        d = a["against_truss"]
        lo, hi = d["interval"]
        print(
            f"{name:24s} {a['group']:6.2%} {a['hits']:4d} {a['within_1']:4d} "
            f"{d['gains']:4d} {d['losses']:4d} {d['group_difference'] * 100:+6.2f} "
            f"[{lo * 100:+.2f},{hi * 100:+.2f}] {d['folds_up']:d}  {b['group']:.2%} {b['hits']}",
            flush=True,
        )


def references(s):
    n = len(s.check)
    return {
        "truss": np.full(n, 18),
        "jade": np.full(n, 9),
        "surface": np.zeros(n, int),
        "optic": s.optic,
    }


def decisions(s, pick):
    for name, v in pick.items():
        idx = np.asarray(v)
        require(
            idx.dtype.kind in "iu"
            and idx.shape == (len(s.check),)
            and np.all((idx >= 0) & (idx < 19))
            and np.all(s.row[s.check, idx] >= 0),
            "Invalid decision " + name,
        )


def selected(v, q, picks):
    return {
        k: (v[np.arange(len(v)), p], q[np.arange(len(q)), p]) for k, p in picks.items()
    }


def coverage(t, s, v, q):
    base = references(s)
    decisions(s, base)
    fixed = selected(v, q, base)
    ever = {}
    groups = dict(
        first=[18, 9],
        first_optic=[18, 9, s.optic],
        all_first=[18, 9, s.optic, 0],
        both_initial=[0, 9],
    )
    for name, seq in groups.items():

        def either(x):
            return np.logical_or.reduce([x[np.arange(len(x)), j] for j in seq])

        ever[name] = either(v), either(q)
    for k in (1, 2, 3, 5, 9):
        for name, cols in (
            ("jade", list(range(9, 9 + k))),
            ("surface", list(range(k))),
            ("pair", list(range(k)) + list(range(9, 9 + k))),
        ):
            for prefix, columns in (("", cols), ("truss+", [18, *cols])):
                ever[f"{prefix}{name}.{k}"] = v[:, columns].any(1), q[:, columns].any(1)
    return assess(t, v, q, fixed), assess(t, v, q, ever)


def evaluate(kit, jade, root, cache, out, choices=None):
    require(not out.exists(), "Choose a new evaluation file")
    with Training(kit) as t:
        s = read(t, cache)
        if choices:
            claim = load(choices)
            require(
                claim["cache"] == digest(s.certificate)
                and claim["predictions"] == digest(claim["choices"]),
                "Different study or predictions",
            )
            picks = {k: np.asarray(v) for k, v in claim["choices"].items()}
            decisions(s, picks)
        v, q, evidence = assemble(t, s, jade, root)
        if choices:
            rows = assess(t, v, q, selected(v, q, picks))
            describe(rows)
            extra = dict(bundle=digest(claim), results=rows)
        else:
            fixed, ever = coverage(t, s, v, q)
            for k, g in {"truss": 2134, "jade": 1846, "optic": 2098}.items():
                require(fixed[k]["cross"]["hits"] == g, "Changed baseline")
            describe(fixed)
            print("COVERAGE ONLY. Choosing with knowledge of the answer.")
            describe(ever)
            extra = dict(fixed=fixed, ceilings=ever)
        masks = sheet.masks(t)
        write(
            out,
            dict(
                cache=digest(s.certificate),
                source=sha(__file__),
                evidence=evidence,
                groups={
                    k: np.column_stack((np.bincount(g), fold)).tolist()
                    for k, (_, g, fold) in masks.items()
                },
                **extra,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "jade", "root", "cache", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--choices", type=Path)
    evaluate(**vars(parser.parse_args()))
