"""Arbor. Fit separable contact families on the purged training folds.

Fit the same within-ligand objective as Shoal. Keep the candidate geometries,
correction and placement policy fixed. The opening comparison is a refit of
the prior without any of the proposed additional terms.
"""

from pathlib import Path
import argparse
import numpy as np
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import read_case
from research.tributary import flint
from research.rapids import current, loom
from . import trellis, motif, leeward

WIDTH = 693
FAMILIES = ("cage", "bond", "brace", "chain", "placement")


def variants(columns):
    if len(columns) != 84 or len(set(columns)) != 84:
        raise ValueError("Unexpected Trellis schema")
    buckets = {
        k: [609 + i for i, key in enumerate(columns) if key.startswith(k + ".")]
        for k in FAMILIES
    }
    if list(map(len, buckets.values())) != [16, 16, 16, 16, 20]:
        raise ValueError("Missing terms")
    base = list(range(609))
    full = list(range(WIDTH))
    spatial = set(leeward.OFFSET)
    designs = {"control": base, "no-center": [i for i in base if i not in spatial]}
    designs.update({k: base + v for k, v in buckets.items()})
    designs.update(
        {
            "clusters": base + buckets["cage"] + buckets["bond"] + buckets["brace"],
            "network": base + buckets["bond"] + buckets["brace"],
            "local": list(range(673)),
            "periphery": base + buckets["chain"] + buckets["placement"],
            "replace": [i for i in full if i not in spatial],
            "frame": [i for i in full if i not in spatial and (i < 609 or i >= 673)],
            "full": full,
            "smooth": full,
            "tight": full,
        }
    )
    return {
        k: dict(
            columns=cols,
            penalty={"smooth": 0.03, "tight": 0.003}.get(k, 0.01),
            parameters=306 + len(cols),
        )
        for k, cols in designs.items()
    }


def inputs(root, item, source):
    row, extra = item
    old = read_case(root / source, row)
    new = read_case(root / ("trellis-" + source), extra)
    x = np.column_stack((old["x"][:, :609], new["x"]))
    if (
        x.shape != (row["poses"], WIDTH)
        or not np.isfinite(x).all()
        or row["id"] != extra["id"]
    ):
        raise ValueError("Mismatched candidate measurements")
    return old["xyz"], x


def fit(kit, root, out):
    with Training(kit) as t:
        items, meta = trellis.verified(t, root)
        records, search = loom.data(t, root / "reach", False)
        trials = variants(meta["code"]["columns"])
        by_key = dict(zip(t.ids, items, strict=True))

        def observe(i):
            item = by_key[i]
            _, x = inputs(root, item, "rhythm")
            first, n, _ = item[0]["counts"]
            case = records[i]
            if len(case.x) != n:
                raise ValueError("Wrong search")
            return current.preference(case, x[first : first + n], case.measured)

        eq = current.fold_equations(t, observe, WIDTH)
        prior, _ = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        models = {}
        for k, (allowed, held) in enumerate(t.folds, 1):
            g, b = eq[k]
            fits = {}
            for key, spec in trials.items():
                cols = spec["columns"]
                beta = flint.solve_score((g, b[:, 1]), spec["penalty"], cols)
                if not np.isfinite(beta).all():
                    raise ValueError("Unstable regression")
                fits[key] = beta[cols].tolist()
            delta = float(
                np.max(np.abs(np.asarray(fits["control"]) - prior[k][0]["shell-tight"]))
            )
            print("Fold", k, "max change on control", delta, flush=True)
            if delta > 0.001:
                raise ValueError("Changed control")
            models[str(k)] = dict(fit=digest(allowed), check=digest(held), coeff=fits)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                input=digest(meta),
                search=search,
                models=models,
                trials=trials,
            ),
        )
        print("Fitted", len(trials), "empirical energies", flush=True)


def verified(t, root, path):
    items, meta = trellis.verified(t, root)
    bundle = load(path)
    designs = variants(meta["code"]["columns"])
    if (
        bundle["data"] != t.provenance()
        or bundle["source"] != sha(__file__)
        or bundle["input"] != digest(meta)
        or designs != bundle["trials"]
    ):
        raise ValueError("Unexpected fit")
    models = {}
    for k, (tr, te) in enumerate(t.folds, 1):
        raw = bundle["models"][str(k)]
        if (
            raw["fit"] != digest(tr)
            or raw["check"] != digest(te)
            or set(raw["coeff"]) != set(designs)
        ):
            raise ValueError("Incorrect fold")
        scores = {}
        for key, v in designs.items():
            w = np.zeros(WIDTH)
            values = np.array(raw["coeff"][key], float)
            if (
                values.shape != (len(v["columns"]),)
                or not np.isfinite(values).all()
                or len(values) + 306 != v["parameters"]
                or v["parameters"] > 999
            ):
                raise ValueError("Unknown energy")
            w[v["columns"]] = values
            scores[key] = w
        models[k] = scores
    return (
        items,
        models,
        {k: v["parameters"] for k, v in designs.items()},
        digest(bundle),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
