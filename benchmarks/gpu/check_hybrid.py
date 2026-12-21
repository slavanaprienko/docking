"""Audit the combined-search pilot on fixed-frame and aligned endpoints."""

from .check_panel import HERE, read, roster, difference


def main():
    release = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    new = read(HERE / "hybrid.csv", "case")
    gpu = read(HERE / "portfolio.csv", "case")
    aligned = read(HERE / "pilot_aligned.csv", "case")
    if (
        set(new) != roster(release)
        or set(aligned) != set(new) - {"self-8UCC_WFQ"}
        or set(gpu) != set(new)
    ):
        raise ValueError("Wrong panel")
    for case, row in new.items():
        if any(x not in ("0", "1", "") for k, x in row.items() if k != "case"):
            raise ValueError("Invalid hit flag")
        for arm in ("cold", "assisted"):
            for method in ("plain", "contest", "shell"):
                for n in (1, 9):
                    if (
                        not int(row[f"{arm}_{method}{n}"])
                        <= int(row[f"{arm}_{method}9"])
                        <= int(row[f"{arm}_union"])
                    ):
                        raise ValueError("Inconsistent hits")
    for panel in ("cross", "self"):
        keys = sorted(k for k in new if release[k]["panel"] == panel)
        for arm in ("cold", "assisted"):
            for n, end in [(1, "first"), (9, "nine")]:
                groups = [release[k]["dependency_cluster"] for k in keys]
                values = {
                    "release": [
                        int(release[k][f"{arm}_adjusted_joint_{end}"] or 0)
                        for k in keys
                    ],
                    "gpu": [int(gpu[k][f"coverage{n}"]) for k in keys],
                }
                for method in ("plain", "contest", "shell"):
                    values[method] = [int(new[k][f"{arm}_{method}{n}"]) for k in keys]
                print(
                    panel,
                    arm,
                    n,
                    {
                        m: (sum(v), difference(values["shell"], v, groups))
                        for m, v in values.items()
                    },
                )
            cases = [k for k in keys if k in aligned]
            groups = [aligned[k]["cluster"] for k in cases]
            scores = [int(new[k][arm + "_aligned_joint"]) for k in cases]
            print(panel, arm, "aligned", len(cases), sum(scores))
            for m in (
                "cold_adjusted",
                "assisted_adjusted",
                "published_gnina",
                "published_gnina_relaxation",
                "published_surfdock_relaxation",
                "published_alphafold3_relaxation",
            ):
                other = [int(aligned[k][m + "_joint"]) for k in cases]
                print(m, sum(other), difference(scores, other, groups))


if __name__ == "__main__":
    main()
