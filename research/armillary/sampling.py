"""Account for every search once, then compare the matched search budgets."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, load, write, digest, sha
from . import daybreak, gemini, pollux, saros, verify
from .samples import require


def totals(original, extra):
    repeat = sum(r["counts"][0] for r in extra)
    new = sum(r["counts"][1] for r in extra if r["shapes"])
    reused = sum(r["counts"][1] for r in extra if not r["shapes"])
    require(
        len(original) == len(extra)
        and len(extra) > 0
        and all(
            m["index"] == r["index"]
            and m["fold"] == r["fold"]
            and 0 <= r["shapes"] <= min(6, r["embedded"])
            and len(r["counts"]) == 2
            and min(r["counts"]) > 0
            and (r["shapes"] > 0 or r["counts"][1] == r["counts"][0])
            for m, r in zip(original, extra, strict=True)
        ),
        "Mismatched search counts",
    )
    old = sum(r["poses"] for r in original)
    times = {
        k: float(np.mean([r[k] for r in extra]))
        for k in ("shared", "repeat", "embedding", "additional", "seconds")
    }
    require(
        min(times.values()) >= 0 and np.isfinite(list(times.values())).all(),
        "Invalid search time",
    )
    return dict(
        cases=len(extra),
        shapes=np.bincount([r["shapes"] for r in extra], minlength=7).tolist(),
        original=old,
        repeat=repeat,
        additional=new,
        shared=reused,
        placements=old + repeat + new,
        seconds=times,
    )


def changes(masks, distances):
    bands = {}
    for key in saros.HEADS:
        record = {}
        for start, end in [
            ("", "r"),
            ("r", "c"),
            ("", "or"),
            ("or", "oc"),
            ("", "orc"),
            ("", "all.orc"),
        ]:
            source = key + ("." + start if start else "")
            name = key + "." + end
            a = distances[source]
            b = distances[name]
            values = verify.measure(masks, a <= 2, b <= 2, b <= 1)
            by = {}
            for task, details in values.items():
                d = details["against_truss"]
                by[task] = dict(
                    added=d["gains"],
                    lost=d["losses"],
                    delta=d["group_difference"],
                    interval=d["interval"],
                    folds_up=d["folds_up"],
                )
            record[(start or "o") + "-" + end] = by
        bands[key] = record
    return bands


def run(kit, base, out, geometry):
    with Training(kit) as t:
        (_, _, prior, current), proof = pollux.read(t, base)
        masks = sheet.masks(t)
        result = {
            k: totals([prior[i] for i in idx], [current[i] for i in idx])
            for k, (idx, *_) in masks.items()
        }
        result["all"] = totals(prior, current)
        if geometry:
            book, stamp = daybreak.check(t, base, base / "gemini")
            meta = load(base / "gemini-dist/manifest.json")
            path = base / "gemini-dist/distance.npy"
            d = np.load(path, allow_pickle=False)
            require(
                book["models"] == gemini.counts()
                and meta["source"] == stamp
                and meta["values"] == sha(path)
                and d.shape == (len(current), len(book["names"]))
                and np.isfinite(d).all()
                and d.min() >= 0,
                "Inconsistent geometry",
            )
            distances = dict(zip(book["names"], d.T, strict=True))
            used = np.array([r["shapes"] == 0 for r in current])
            for key in saros.HEADS:
                for a, b in [
                    ("r", "c"),
                    ("or", "oc"),
                    ("or", "orc"),
                    ("all.or", "all.orc"),
                ]:
                    require(
                        np.array_equal(
                            distances[key + "." + a][used],
                            distances[key + "." + b][used],
                        ),
                        "Duplicate placements changed a decision",
                    )
            proof["comparison"] = digest(meta)
            result["distance_only"] = changes(masks, distances)
        write(out, dict(source=sha(__file__), inputs=proof, **result))
        print(result["all"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--geometry", action="store_true")
    run(**vars(p.parse_args()))
