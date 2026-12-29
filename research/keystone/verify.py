"""Verify the anonymous training ledger using Python and NumPy only."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from research.tributary.kit import load, sha, digest
from research.tributary.snapshot import runtime_files
from research.quartz.verify import qualify, close, require
from .compact import summary
from .validation.freeze import COUNT, FILES, MODEL, POLICY, check

BASE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent / "evidence"
TASKS = {"cross": (3521, 92, 1846), "redock": (948, 145, 642)}


def read(folder, stem):
    return json.loads(gzip.decompress((folder / (stem + ".json.gz")).read_bytes()))


def uncertainty(rates):
    """Use identical group samples for all methods, in bounded memory."""
    n = rates.shape[1]
    idx = np.random.default_rng(17).choice(n, size=(10000, n))
    samples = np.zeros((len(idx), n))
    np.add.at(samples, (np.arange(len(idx))[:, None], idx), 1.0)
    result = []
    for j in range(0, len(rates), 64):
        mean = rates[j : j + 64] @ samples.T / n
        result.append(np.quantile(mean, [0.025, 0.975], axis=1).T)
    return np.concatenate(result)


def assess(rows, groups, task):
    total, ng, prior = TASKS[task]
    g = np.asarray(groups)
    require(g.shape == (ng, 6) and g.dtype.kind == "i", "Wrong group table")
    fold, n, geo, geostrict, joint, strict = g.T
    require(
        set(fold) == set(range(1, 6))
        and n.sum() == total
        and joint.sum() == prior
        and np.all(n > 0)
        and np.all(
            (0 <= strict)
            & (strict <= joint)
            & (joint <= geo)
            & (geo <= n)
            & (strict <= geostrict)
            & (geostrict <= geo)
        ),
        "Invalid counts for the control",
    )
    parts = np.array([r[task]["paired"] for r in rows])
    require(
        parts.shape == (len(rows), ng, 3) and parts.dtype.kind == "i",
        "Expected integer group counts",
    )
    hits, one, gained = parts.transpose(2, 0, 1)
    control = np.array([geo if r["metric"] == "distance" else joint for r in rows])
    lost = control + gained - hits
    require(
        np.all(parts >= 0)
        and np.all(
            (one <= hits)
            & (hits <= n)
            & (gained <= hits)
            & (gained <= n - control)
            & (lost >= 0)
            & (lost <= control)
        ),
        "Impossible paired result",
    )
    rates = hits / n
    delta = (hits - control) / n
    intervals = uncertainty(rates)
    changes = uncertainty(delta)
    for j, r in enumerate(rows):
        s = r[task]
        d = s["versus_jade"]
        require(
            s["cases"] == total
            and s["groups"] == ng
            and s["hits"] == hits[j].sum()
            and s["within_1"] == one[j].sum()
            and d["gains"] == gained[j].sum()
            and d["losses"] == lost[j].sum()
            and d["groups_up"] == (delta[j] > 0).sum()
            and d["groups_down"] == (delta[j] < 0).sum(),
            "Wrong pooled or paired counts",
        )
        close([s["group"], d["group_difference"]], [rates[j].mean(), delta[j].mean()])
        close(s["interval"], intervals[j])
        close(d["interval"], changes[j])
        require(len(s["folds"]) == 5, "Missing fold")
        for k, x in enumerate(s["folds"], 1):
            mask = fold == k
            require(
                x["fold"] == k and x["net"] == (hits[j] - control[j])[mask].sum(),
                "Wrong fold count",
            )
            close(x["delta"], delta[j, mask].mean())


def recount(data):
    require(
        data["training"]["role"] == "train"
        and data["training"]["cases"] == 4469
        and data["bootstrap"]
        == dict(seed=17, draws=10000, unit="protein group", selection_adjusted=False)
        and data["group_columns"]
        == ["fold", "n", "distance", "strict_distance", "joint", "strict_joint"]
        and data["paired_columns"] == ["hits", "strict", "gained"],
        "Incorrect protocol",
    )
    records = data["results"]
    names = {(r["stage"], r["method"], r["metric"]): r for r in records}
    require(len(names) == len(records) == 840, "Incomplete or repeated comparisons")
    for row in records:
        require(
            row["metric"] in ("joint", "distance") and 0 < row["parameters"] <= 2000,
            "Unexpected endpoint or model size",
        )
        require(
            row["qualifies"] == (row["metric"] == "joint" and qualify(row)),
            "Incorrect training decision",
        )
    for task in TASKS:
        assess(records, data["groups"][task], task)
    return names


def components(study):
    for task, values in study["tasks"].items():
        columns = values["columns"]
        raw = np.asarray(values["groups"])
        require(
            raw.dtype.kind == "i"
            and len(set(columns)) == len(columns)
            and raw.shape == (TASKS[task][1], len(columns)),
            "Wrong component evidence",
        )
        g = dict(zip(columns, raw.T, strict=True))
        for edge, r in values["components"].items():
            a, b = edge.split("-")
            gain = g["gain." + edge]
            loss = g[a] + gain - g[b]
            require(
                np.all(
                    (loss >= 0) & (gain >= 0) & (loss <= g[a]) & (gain <= g["n"] - g[a])
                ),
                "Unmatched component results",
            )
            delta = (g[b] - g[a]) / g["n"]
            close(
                [g[a].sum(), g[b].sum(), gain.sum(), loss.sum(), delta.mean()],
                [r["before"], r["after"], r["gains"], r["losses"], r["difference"]],
            )
            close(r["interval"], uncertainty(delta[None])[0])
        for source in values["diagnostic"].values():
            for strata in source.values():
                for k in ("jade", "crown"):
                    require(
                        sum(item[k]["after"] for item in strata.values())
                        == g["truss"].sum()
                        and sum(item[k]["before"] for item in strata.values())
                        == g[k].sum()
                        and sum(item[k]["cases"] for item in strata.values())
                        == g["n"].sum(),
                        "Missing cases in diagnosis",
                    )


def run(folder=HERE):
    data = read(folder, "folds")
    records = recount(data)
    with (folder / "trials.csv").open(encoding="utf-8") as f:
        text = list(csv.DictReader(f))
    require(
        text == [{k: str(v) for k, v in summary(r).items()} for r in records.values()],
        "CSV and group data disagree",
    )
    components(read(folder, "impact"))
    study = read(folder, "soundings")
    for task in TASKS:
        x = study["tasks"][task]["overall"]
        require(
            x["hits"] + x["rank"] + x["shortlist"] + x["pool"] == TASKS[task][0],
            "Miss attribution",
        )
    truss = records["truss", "truss", "joint"]
    require(
        truss["qualifies"] and truss["parameters"] == sum(COUNT.values()),
        "Different qualified candidate",
    )
    proof = load(folder / "decision.json")
    require(
        proof["train"] == data["training"]
        and proof["control"] == data["base"]
        and proof["scores"]["truss"]["score"] == truss["proof"],
        "Wrong scoring certificate",
    )
    freeze = load(folder / "freeze.json")
    model = load(folder / "training.json")
    cases = proof["scores"]["truss"]["results"]["truss"]
    for task in TASKS:
        for key in ("hits", "within_1", "group", "cases", "groups"):
            close(truss[task][key], cases[task][key])
    require(
        freeze["policy"] == POLICY
        and freeze["candidate"] == model["candidate"]
        and freeze["decision"] == digest(proof)
        and sha(BASE / MODEL) == model["sha256"],
        "Different frozen artifact",
    )
    raw = runtime_files(freeze, FILES, BASE)
    check(
        raw,
        model,
        proof,
        load(folder / "physical.json"),
        load(folder / "replay.json"),
        load(folder / "source.json"),
    )
    print(
        "Verified",
        len(records),
        "rows including",
        sum(r["metric"] == "joint" for r in records.values()),
        "joint comparisons.",
        sum(r["qualifies"] for r in records.values()),
        "training passes.",
    )
    print(
        "Truss",
        truss["cross"]["hits"],
        "of",
        truss["cross"]["cases"],
        f"{truss['cross']['group']:.3%} group mean,",
        truss["parameters"],
        "fitted coefficients.",
    )


if __name__ == "__main__":
    run()
