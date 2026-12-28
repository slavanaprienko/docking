"""Can a receptor-side estimate of water replacement help choose a pose?"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse
import multiprocessing

from research.tributary.kit import Training, sha
from . import choose, assess, vault, tissue


def features(names):
    reference = tissue.selections(names)["balance"]
    lagoon = tuple(s for s in names if s.startswith("lagoon."))
    if len(lagoon) != 150:
        raise ValueError("Different receptor terms")
    compact = tuple(
        k
        for k in lagoon
        if k.startswith(("lagoon.shield.", "lagoon.patch.", "lagoon.bridge."))
    )
    return {
        "dry": reference,
        "wall": choose.define(names, "induced") + lagoon,
        "water": reference + compact,
        "patch": reference + tuple(k for k in lagoon if k.startswith("lagoon.patch.")),
        "both": reference + lagoon,
    }


def trial(item):
    label, terms, form, limit, r, balance = item
    cfg = choose.Trial(label, form, r, limit, balance, cap=2000)
    name = f"{label}-{form}-{limit}-{r:g}-{balance:g}"
    prediction, fit = choose.exercise(_t, _b, cfg, terms)
    return name, prediction, fit, asdict(cfg)


def run(kit, root, out, workers):
    global _t, _b
    with Training(kit) as _t:
        _b = vault.assemble(_t, root, [root / "polar", root / "skin", root / "lagoon"])
        assess.control(_b)
        models = features(_b.names)
        plans = [
            (label, cols, how, n, r, b)
            for label, cols in models.items()
            for how, n, r, b in (
                ("ridge", 5, 0.14, 0.5),
                ("duel", 9, 0.10, 0.5),
                ("duel", 5, 0.10, 0.5),
                ("duel", 9, 0.035, 0.5),
                ("duel", 9, 0.3, 0.5),
                ("duel", 9, 0.1, 1.0),
                ("duel", 9, 0.1, 0.0),
            )
        ]
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            trials = list(ex.map(trial, plans))
        assess.audit(
            _t,
            _b,
            dict(
                lagoon=sha(__file__),
                choose=sha(choose.__file__),
                vault=sha(vault.__file__),
                tissue=sha(tissue.__file__),
            ),
            out,
            trials,
            cap=2000,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
