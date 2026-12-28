"""Isolate the surface, directional polar and protein response fits at constant search.

These are retrospective training diagnostics. Never select a model in this module.
All differences use the original 92 cross-docking or 145 redocking groups.
"""

import argparse
import json
import numpy as np

from .verify import HERE, TASKS, read, uncertainty

# Compare a series of scores with the same correction, no challenger, and 0.03
# regularization. Surface alone only has a distance screen in the saved ledger.
MODELS = {
    "J": ("baseline", "jade"),
    "P": ("port", "fixed"),
    "PR": ("port", "induced"),
    "S": ("shoal", "surface"),
    "SP": ("shoal", "cover"),
    "SPR": ("shoal", "shell"),
    "J3": ("concert", "folio-plus"),
    "SP3": ("dovetail", "rigid"),
    "SPR3": ("dovetail", "coupled"),
    "T3": ("dovetail", "strong"),
}
CONTRASTS = {
    "polar": ("P", "J"),
    "response_with_polar": ("PR", "P"),
    "surface_with_polar": ("SP", "P"),
    "surface_with_response_and_polar": ("SPR", "PR"),
    "response_with_surface_and_polar": ("SPR", "SP"),
    "surface": ("S", "J"),
    "polar_with_surface": ("SP", "S"),
    "combined": ("SPR", "J"),
    "combined_third_search": ("SPR3", "J3"),
    "response_with_third_search": ("SPR3", "SP3"),
    "weaker_penalty_third_search": ("T3", "SPR3"),
    "third_search": ("J3", "J"),
    "third_search_with_combined": ("SPR3", "SPR"),
    "search_score_interaction": ("SPR3", "SPR", "J", "J3"),
    "surface_polar_interaction": ("SP", "P", "J", "S"),
}


def isolate(data, task, metric):
    if task not in TASKS or metric not in ("distance", "joint"):
        raise ValueError("Unexpected evaluation")
    sizes = np.array(data["groups"][task])[:, 1]
    if len(sizes) != TASKS[task][1] or sum(sizes) != TASKS[task][0] or min(sizes) < 1:
        raise ValueError("Invalid groups")
    assays = {
        (row["stage"], row["method"]): row[task]
        for row in data["results"]
        if row["metric"] == metric
    }
    counts = {}
    for name, source in MODELS.items():
        if metric == "joint" and name == "S":
            continue
        table = assays[source]
        hits = np.array(table["paired"])[:, 0]
        if (
            hits.shape != sizes.shape
            or np.any((hits < 0) | (hits > sizes))
            or hits.sum() != table["hits"]
        ):
            raise ValueError("Wrong denominators or hit counts")
        counts[name] = hits
    deltas = {}
    for name, terms in CONTRASTS.items():
        if set(terms) <= counts.keys():
            deltas[name] = sum(
                counts[p] - counts[q]
                for p, q in zip(terms[::2], terms[1::2], strict=True)
            )
    rates = np.stack(list(deltas.values())) / sizes
    bounds = uncertainty(rates)
    return dict(
        scores={
            k: dict(hits=int(v.sum()), rate=float((v / sizes).mean()))
            for k, v in counts.items()
        },
        contrasts={
            k: dict(
                net=int(v.sum()),
                delta=float(x.mean()),
                interval=ci.tolist(),
                up=int((v > 0).sum()),
                down=int((v < 0).sum()),
            )
            for (k, v), x, ci in zip(deltas.items(), rates, bounds, strict=True)
        },
    )


def summarize(folder=HERE):
    data = read(folder, "folds")
    return {
        task: {metric: isolate(data, task, metric) for metric in ("joint", "distance")}
        for task in TASKS
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    if parser.parse_args().json:
        print(json.dumps(summarize(), sort_keys=True, indent=2, allow_nan=False))
    else:
        for task, analysis in summarize().items():
            for metric, table in analysis.items():
                print(
                    task, metric, "net  group pp  paired 95% interval  groups up/down"
                )
                for k, value in table["contrasts"].items():
                    a, b = value["interval"]
                    print(
                        f"{k:<36} {value['net']:+4} {100 * value['delta']:+6.2f} [{100 * a:+.2f}, {100 * b:+.2f}] "
                        f"{value['up']}/{value['down']}"
                    )
