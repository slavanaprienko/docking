"""Bind a successful purged run to the training recipe and deployment parity audit."""

import argparse
from pathlib import Path

from docking.rapids import jade
from research.tributary.kit import digest, load, write, sha
from research.tributary.audit import require
from research.tributary.sample import read_jobs
from . import loom, parity


def qualify(scores, tag, audit, base, out):
    report = load(scores)
    chosen = report["evidence"][tag]
    controls = report["metrics"]["rank"]
    macros = report["metrics"][tag]
    baseline = controls["cross"]
    change = report["paired"]["cross"]["rank to " + tag]
    gain = macros["cross"]["group"] - baseline["group"]
    require(
        baseline["hits"] == 1604
        and baseline["groups"] == 92
        and baseline["cases"] == 3521
        and abs(baseline["group"] - 0.47179) < 1.0e-5
        and gain >= 0.05
        and abs(gain - change["group_difference"]) < 1.0e-10,
        "no qualifying training improvement",
    )
    receipt = load(audit)
    require(
        receipt["candidate"] == chosen["entry"]
        and receipt["training"] == report["protocol"]
        and receipt["cases"] == 4469
        and receipt["complete_searches"] > 0
        and receipt["inference"] == sha(jade.__file__)
        and receipt["source"] == sha(parity.__file__)
        and receipt["method"] == "reduced-raw-0.03-registered"
        and chosen["method"] == ("wick" if receipt["hydrogens"] else receipt["policy"]),
        "wrong parity receipt",
    )
    folded = load(base / "jade/manifest.json")
    require(
        folded["data"] == receipt["training"]
        and receipt["rank_fits"] == digest(folded)
        and receipt["force_fits"] == digest(load(base / "eddy/manifest.json"))
        and folded["pools"] == ["reach"]
        and folded["final"] is False
        and folded["source"] == sha(loom.__file__),
        "different fit",
    )
    first = load(base / "first/manifest.json")
    rows = read_jobs(base / "first")
    require(
        digest(rows) == first["jobs_sha256"]
        and first["data"] == receipt["training"]
        and not first["fitted"],
        "different force data",
    )
    recipe = dict(
        training=digest(receipt["training"]),
        scorecard=digest(report),
        parity=digest(receipt),
        comparison=tag,
        policy=receipt["policy"],
        hydrogens=receipt["hydrogens"],
        search=receipt["searches"],
        rank_searches=folded["pools"],
        rank_budget=[m["search"] for m in folded["lineage"]],
        force_search="first",
        force_budget=first["settings"],
        ranking=receipt["recipe"],
        force_ridge=0.02,
        coordinates=[
            digest([r["sha256"] for r in rows]),
            *[m["coordinates"] for m in folded["lineage"]],
        ],
        coefficients=679,
        control=baseline["hits"],
        hits=macros["cross"]["hits"],
        cases=baseline["cases"],
        improvement=gain,
    )
    write(out, recipe)
    print(tag, round(gain * 100, 3), digest(recipe))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("tag")
    for n in ("audit", "base", "out"):
        p.add_argument(n, type=Path)
    qualify(**vars(p.parse_args()))
