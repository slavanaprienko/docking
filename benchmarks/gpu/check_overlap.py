"""Break down the aligned hybrid comparison by observed training overlap."""

from .check_panel import HERE, read, difference, roster


def main():
    prior = read(HERE / "pilot_aligned.csv", "case")
    flags = read(HERE / "overlap.csv", "case")
    new = read(HERE / "hybrid.csv", "case")
    if (
        set(flags) != set(new)
        or set(flags)
        != roster(read(HERE.parent / "results/precision09/paired_cases.csv", "id"))
        or set(prior) != set(flags) - {"self-8UCC_WFQ"}
    ):
        raise ValueError("Unexpected roster")
    labels = [
        f"{model}_{field}"
        for model in ("contest", "shell")
        for field in ("protein", "structure", "graph", "component")
    ]
    for label in labels:
        if not all(r[label] in ("0", "1") for r in flags.values()):
            raise ValueError("Invalid overlap flag")
        print(label, sum(int(r[label]) for r in flags.values()))
    for panel in ("cross", "self"):
        panel_ids = sorted(k for k in prior if prior[k]["panel"] == panel)
        for subset in ("seen", "unseen", "strict"):
            if subset == "strict":
                keys = [k for k in panel_ids if all(flags[k][s] == "0" for s in labels)]
            else:
                keys = [
                    k
                    for k in panel_ids
                    if (flags[k]["contest_protein"] == "1") == (subset == "seen")
                ]
            groups = [prior[k]["cluster"] for k in keys]
            x = [int(new[k]["cold_aligned_joint"]) for k in keys]
            print(panel, subset, len(keys), len(set(groups)), sum(x))
            for method in (
                "cold_adjusted",
                "published_gnina_relaxation",
                "published_surfdock_relaxation",
                "published_alphafold3_relaxation",
            ):
                y = [int(prior[k][method + "_joint"]) for k in keys]
                print(method, sum(y), difference(x, y, groups))


if __name__ == "__main__":
    main()
