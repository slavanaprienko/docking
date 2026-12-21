"""Check historical geometry and paired physical recovery on saved GPU poses."""

from collections import Counter
import numpy as np
from .check_panel import HERE, read, difference, fixed


def report(rows, group, models, baseline):
    groups = [r[group] for r in rows]
    print(len(rows), len(set(groups)))
    for n in ("1", "9"):
        hits = {}
        for model in models:
            a = np.array([int(r[model + n]) for r in rows])
            if not set(a) <= {0, 1} or any(
                int(r[model + "1"]) > int(r[model + "9"]) for r in rows
            ):
                raise ValueError("Invalid hit flags")
            hits[model] = a
        print(n, {k: int(x.sum()) for k, x in hits.items()})
        a, b = hits["mix"], hits[baseline]
        print(
            "mix vs",
            baseline,
            int(sum(a > b)),
            int(sum(a < b)),
            difference(a, b, groups),
        )
        print(
            "union between tree and network"
            if "tree" in hits
            else "union between base and mix",
            int((b | hits.get("tree", a)).sum()),
        )
        if "mix_prior" in hits:
            print(
                "with rank",
                difference(hits["mix_prior"], hits["network_prior"], groups),
            )


def main():
    data = read(HERE / "contrast_history.csv", "case")
    if Counter(k.split("-")[0] for k in data) != {"cross": 993, "self": 1196}:
        raise ValueError("Incomplete validation")
    for panel in ("cross", "self"):
        rows = [v for k, v in data.items() if k.startswith(panel + "-")]
        print("historical", panel)
        report(
            rows,
            "accession",
            ["network", "tree", "mix", "network_prior", "tree_prior", "mix_prior"],
            "network",
        )
    trial = read(HERE / "pilot_paired.csv", "case")
    original = read(HERE / "hybrid.csv", "case")
    extra = read(HERE / "extension_paired.csv", "case")
    rerank = read(HERE / "contrast_replay.csv", "case")
    if set(rerank) != set(trial) | set(extra) or set(trial) & set(extra):
        raise ValueError("Inconsistent study panels")
    for name, study in [("extension", extra), ("pilot", trial)]:
        for k, r in study.items():
            control = (
                fixed(r, "cold")[1:]
                if study is extra
                else tuple(int(original[k]["cold_shell" + str(i)]) for i in (1, 9))
            )
            if (
                tuple(int(rerank[k]["base" + str(i)]) for i in (1, 9)) != control
                or r["cluster"] != rerank[k]["cluster"]
            ):
                raise ValueError(f"Control mismatch in {k}")
        aligned = read(HERE / (name + "_aligned.csv"), "case")
        for panel in ("cross", "self"):
            print(name, panel)
            keys = [
                k
                for k, r in study.items()
                if r["panel"] == panel and k != "self-8UCC_WFQ"
            ]
            if set(keys) != {k for k, r in aligned.items() if r["panel"] == panel}:
                raise ValueError("Missing external results")
            groups = [study[k]["cluster"] for k in keys]
            a = [int(rerank[k]["aligned_mix"]) for k in keys]
            base = [
                int(
                    aligned[k]["cold_joint"]
                    if study is extra
                    else original[k]["cold_aligned_joint"]
                )
                for k in keys
            ]
            if base != [int(rerank[k]["aligned_base"]) for k in keys] or not set(a) <= {
                0,
                1,
            }:
                raise ValueError("Invalid aligned result")
            print("aligned", sum(a), sum(base), difference(a, base, groups))
            for other in (
                "cold_adjusted",
                "published_gnina_relaxation",
                "published_surfdock_relaxation",
            ):
                vals = [int(aligned[k][other + "_joint"]) for k in keys]
                print(other, sum(vals), difference(a, vals, groups))
            report(
                [rerank[k] for k, r in study.items() if r["panel"] == panel],
                "cluster",
                ["base", "mix"],
                "base",
            )


if __name__ == "__main__":
    main()
