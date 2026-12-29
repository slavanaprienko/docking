"""Recount frozen choices on all original training denominators.

The upper-bound rows have access to the joint verdict and cannot be used to
make predictions. The other rows must specify one available slot per case.
"""

import argparse
from pathlib import Path
import numpy as np
from research.tributary.kit import Training, load, write, digest, sha
from research.rapids.compare import checked
from research.keystone import sheet
from . import sundial, umbra, outcomes, apogee, nadir
import json
from .samples import STUDY, require


def independent(base, rows, old):
    folder = base / "nadir"
    meta = load(folder / "manifest.json")
    distances, stamp = apogee.data(base, check=True)
    require(
        meta["source"] == sha(nadir.__file__)
        and meta["geometry"] == stamp
        and meta["table"] == digest(rows)
        and meta["checks"] == sha(umbra.__file__)
        and meta["scoring"] == sha(base / "ephemeris/scoring.json")
        and meta["evaluator"] == umbra.EVALUATOR
        and meta["config"] == umbra.CONFIG
        and meta["protocol"] == umbra.PROTOCOL
        and meta["verdicts"] == sha(folder / "verdicts.jsonl"),
        "Different scoring provenance",
    )
    with (folder / "verdicts.jsonl").open() as f:
        outcomes = sorted(map(json.loads, f), key=lambda r: r["index"])
    for k, (v, d, o) in enumerate(zip(outcomes, distances, old, strict=True)):
        require(
            v["index"] == k
            and v["source"] == d["source"]
            and len(v["poses"]) == len(d["poses"]),
            "Mismatched outcome source",
        )
        for j, (pair, r) in enumerate(zip(v["poses"], d["poses"], strict=True)):
            if pair[1] == -1:
                ref = o["evaluations"]["truss"]
                require(
                    abs(ref["rmsd"] - r) < 0.001 and ref["geometry"] == (r <= 2.0),
                    "Different original choice",
                )
                v["poses"][j] = [ref["rmsd"], int(bool(ref["failed"]))]
            else:
                require(
                    abs(r - pair[0]) <= 0.001 and (r <= 2.0) == (pair[0] <= 2.0),
                    "Geometry mismatch",
                )
    return outcomes, stamp


def verdicts(t, s, base, root):
    table = base / "azimuth"
    rows = load(table / "manifest.json")
    require(digest(rows) == s.header["input"], "Unmatched proposals")
    prior = load(STUDY / "decision.json")["scores"]["truss"]["score"]
    old, _ = checked(t, root / "truss-pb", None, expected=prior)
    if s.header["criterion"] == "joint":
        labels, stamp = umbra.read(base / "umbra", table, rows["rows"], check=True)
    else:
        labels, stamp = independent(base, rows, old)
    require(stamp == s.header["targets"], "Disconnected fitting outcomes")
    held = s.check
    hit = np.zeros((len(held), 17), bool)
    strict = np.zeros_like(hit)
    for i, (j, row) in enumerate(zip(held, labels, strict=True)):
        valid = s.grid[j] >= 0
        dist, h = sundial.decode(row["poses"])
        require(valid.sum() == len(dist), "Wrong check size")
        hit[i, valid] = h
        strict[i, valid] = h & (dist <= 1)
    chosen = s.choice[held]
    for i, row in enumerate(labels):
        require(row["poses"][chosen[i]][1] is not None, "Unverified Truss first pose")
    idx = np.arange(len(held))
    for i, item in enumerate(old):
        v = item["evaluations"]["truss"]
        require(
            v["hit"] == hit[i, chosen[i]]
            and (v["hit"] and v["rmsd"] <= 1.0) == strict[i, chosen[i]],
            "Changed control outcome",
        )
    return hit, strict, hit[idx, chosen]


def measure(masks, control, hit, strict):
    report = sheet.stats(masks, control, hit, strict)
    for item in report.values():
        diff = item["against_truss"] = item.pop("versus_jade")
        diff["folds_up"] = sum(r["delta"] > 0 for r in item["folds"])
    return report


def qualify(r):
    m = r["cross"]
    d = m["against_truss"]
    return (
        m["group"] >= 0.6725
        and m["hits"] >= 2240
        and m["within_1"] >= 972
        and d["interval"][0] > 0
        and d["folds_up"] >= 4
        and r["redock"]["group"] >= 0.7027780818345601 - 0.02
    )


def bounds(masks, control, v, q):
    groups = {
        "firsts": [0, 9, 13],
        **{f"primary-{n}": list(range(n)) for n in (2, 3, 5, 9)},
        "six": list(range(9, 13)),
        "focus": list(range(13, 17)),
        "primary-and-six": list(range(13)),
        "primary-and-focus": [*range(9), *range(13, 17)],
        "complete": list(range(17)),
    }
    out = {}
    for k, cols in groups.items():
        a, b = v[:, cols].any(1), q[:, cols].any(1)
        out[k] = measure(masks, control, a, b)
    return out


def evaluate(kit, base, root, cache, predictions, out, include_bounds=False):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        record = load(predictions)
        require(
            record["study"] == digest(s.header)
            and record["predictions"] == digest(record["choices"]),
            "Not a frozen prediction set",
        )
        picks = {name: np.asarray(w) for name, w in record["choices"].items()}
        sundial.frozen(s, picks)
        v, q, control = verdicts(t, s, base, root)
        idx = np.arange(len(t.ids))
        masks = sheet.masks(t)
        results = {}
        for name, slots in picks.items():
            r = measure(masks, control, v[idx, slots], q[idx, slots])
            r["qualifies"] = bool(qualify(r))
            results[name] = r
        outcomes.describe(results)
        oracle = {}
        if include_bounds:
            oracle = bounds(masks, control, v, q)
            firsts = np.stack(
                (
                    np.asarray(s.choice[s.check]),
                    np.full(len(idx), 9),
                    np.full(len(idx), 13),
                ),
                axis=1,
            )
            oracle["truss-and-firsts"] = measure(
                masks,
                control,
                v[idx[:, None], firsts].any(1),
                q[idx[:, None], firsts].any(1),
            )
            print("Diagnostic upper bounds")
            outcomes.describe(oracle)
        write(
            out,
            dict(
                source=sha(__file__),
                input=digest(record),
                cache=digest(s.header),
                results=results,
                ceilings=oracle,
                groups={
                    k: np.column_stack((np.bincount(g), fold)).tolist()
                    for k, (_, g, fold) in masks.items()
                },
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "base", "root", "cache", "predictions", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--include-bounds", action="store_true")
    evaluate(**vars(p.parse_args()))
