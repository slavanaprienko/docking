"""Score frozen choices among adjusted poses with the original Truss control.

Only this side of the study may open the single-exclusion decisions.
The controls for Escapement and Balance come from independently scored
candidate batches. Require identical case and group verdicts.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from research.keystone import sheet
from research.tributary.kit import Training, load, sha, digest, write
from . import daybreak, outcomes, sundial, verify, zenith, zodiac
from .samples import require


def old_choices(s, base):
    bundles = {}
    refs = {}
    for file in ("arcjoint", "analemma"):
        b = load(base / (file + ".json"))
        require(
            b["study"] == digest(s.header) and digest(b["choices"]) == b["predictions"],
            "Unrecognized old selections",
        )
        bundles[file] = b
        refs[file] = digest(b)
    old = {"control": s.choice[s.check]}
    cost = {"control": 2943}
    for n in (5, 9):
        tag = f"rings.{n}.first.hold1.25"
        name = f"rings{n}.both.oriented"
        old[name] = np.array(bundles["arcjoint"]["choices"][tag])
        cost[name] = 3211
        for method, margin in (("first", "1.25"), ("pair", "0.5")):
            tag = f"response.rings.{n}.{method}.hold{margin}"
            old[tag] = np.array(bundles["analemma"]["choices"][tag])
            cost[tag] = 3273
    return old, cost, refs


def exact(t, base, tag, verdicts):
    book, stamp = daybreak.check(t, base, base / tag)
    folder = base / verdicts
    scored = load(folder / "manifest.json")
    file = folder / "progress.jsonl"
    require(
        scored["source"] == stamp and scored["results"] == sha(file),
        "Unverified previous decisions",
    )
    with file.open() as f:
        rows = sorted(map(json.loads, f), key=lambda a: a["index"])
    daybreak.filecheck(scored, book["rows"], rows)
    return {k: [v["answers"][j] for v in rows] for j, k in enumerate(book["names"])}


def reference(t, s, base, d, y, masks, control):
    old, _, links = old_choices(s, base)
    log = {
        k: load(base / "analysis" / (k + ".json"))["results"]
        for k in ("escapement", "balance")
    }
    past = {
        **exact(t, base, "escapement", "hourglass"),
        **exact(t, base, "balance", "plummet"),
    }
    for name, slot in old.items():
        ids = s.grid[s.check, slot]
        require(
            ids.min() >= 0 and min(y[ids]) >= 0 and np.isfinite(d[ids]).all(),
            "Missing corrections",
        )
        for i, (j, (r, flag)) in enumerate(zip(ids, past[name], strict=True)):
            ok = control[i] if flag == -1 else r <= 2.0 and flag == 0
            require(
                abs(d[j] - r) < 0.001
                and (d[j] <= 2.0) == (r <= 2.0)
                and (d[j] <= 1.0) == (r <= 1.0)
                and bool(y[j]) == bool(ok),
                "Different first-pose verdict",
            )
        check = verify.measure(
            masks, control, y[ids] > 0, (y[ids] > 0) & (d[ids] <= 1.0)
        )
        r = log["escapement" if name.startswith("rings") else "balance"][name]
        require(
            all(check[k]["paired"] == r[k]["paired"] for k in ("cross", "redock")),
            "Changed adjusted endpoint",
        )
    return links


def hits(s, d, y):
    grid = s.grid[s.check, :9]
    active = grid >= 0
    valid = active & (y[grid] == 1)
    require(
        np.isfinite(d[grid[active]]).all() and np.isin(y[grid[active]], [0, 1]).all(),
        "Incomplete held-out checks",
    )
    return valid, valid & (d[grid] <= 1.0)


def run(kit, base, train, file, out, diagnose=False):
    with Training(kit) as t:
        s, _, _, _, cert = zenith.read(t, base)
        selected = load(file)
        require(
            selected["study"] == digest(s.header)
            and selected["predictions"] == digest(selected["choices"])
            and set(selected["models"]) == set(selected["choices"]),
            "Not sealed",
        )
        picks = {k: np.array(v) for k, v in selected["choices"].items()}
        sundial.frozen(s, picks)
        require(
            all(v.max() < 9 for v in picks.values())
            and all(
                m["source_hash"] == cert and 0 < m["count"] <= 4096
                for m in selected["models"].values()
            ),
            "Different correction or proposal budget",
        )
        masks = sheet.masks(t)
        before, _, control = verify.verdicts(t, s, base, train)
        d, y, key = zodiac.read(base, s, check=True)
        comparisons = reference(t, s, base, d, y, masks, control)
        joint, tight = hits(s, d, y)
        idx = np.arange(len(t.ids))
        results = {}
        for k, v in picks.items():
            result = verify.measure(masks, control, joint[idx, v], tight[idx, v])
            result["qualifies"] = bool(verify.qualify(result))
            results[k] = result
        ceilings = {}
        shifts = {}
        if diagnose:
            for n in (1, 3, 5, 9):
                valid = joint[:, :n].any(1)
                initial = before[:, :n].any(1)
                name = f"any-{n}"
                ceilings[name] = verify.measure(
                    masks, control, valid, tight[:, :n].any(1)
                )
                shifts[name] = verify.measure(
                    masks, initial, valid, tight[:, :n].any(1)
                )
        outcomes.describe(results)
        write(
            out,
            dict(
                source=sha(__file__),
                scores=key,
                comparison=comparisons,
                input=digest(selected),
                results=results,
                ceilings=ceilings,
                shifts=shifts,
                groups={
                    k: np.column_stack((np.bincount(g), fold)).tolist()
                    for k, (_, g, fold) in masks.items()
                },
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "train", "file", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--diagnose", action="store_true")
    run(**vars(p.parse_args()))
