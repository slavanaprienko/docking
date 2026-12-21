"""Compare repaired H100 shortlists against the paired 0.9 release."""

from .check_panel import HERE, read, roster, difference


def main():
    prior = read(HERE.parent / "results/precision09/paired_cases.csv", "id")
    current = read(HERE / "portfolio.csv", "case")
    repaired = read(HERE / "repair.csv", "case")
    if set(current) != roster(prior):
        raise ValueError("Panel mismatch")
    for panel in ("cross", "self"):
        keys = sorted(k for k in current if prior[k]["panel"] == panel)
        groups = [prior[k]["dependency_cluster"] for k in keys]

        def counts(method):
            vals = [int(current[k][method]) for k in keys]
            if not set(vals) <= {0, 1}:
                raise ValueError("Invalid flag")
            return vals

        print(panel, len(keys), len(set(groups)), sum(counts("union")))
        for n, label in [(1, "first"), (9, "nine")]:
            base = counts(f"broad{n}")
            if base != [
                int(repaired[k]["fixed_" + ("joint" if n == 1 else "nine")])
                for k in keys
            ]:
                raise ValueError("Control mismatch")
            new = counts(f"coverage{n}")
            print(n, "coverage", sum(new))
            for arm in (
                "cold_adjusted",
                "assisted_adjusted",
                "broad",
                "grid",
                "alternate",
            ):
                if arm.endswith("adjusted"):
                    old = [int(prior[k][arm + "_joint_" + label] or 0) for k in keys]
                else:
                    old = counts(arm + str(n))
                print(arm, sum(old), difference(new, old, groups))


if __name__ == "__main__":
    main()
