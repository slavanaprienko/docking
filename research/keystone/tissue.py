"""Test surface coverage and compare the extra linear budget on identical lists."""

import argparse
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing

from research.tributary.kit import Training, sha
from . import vault, choose, assess


def selections(names):
    contact = choose.define(names, "full")
    surface = tuple(n for n in names if n.startswith("skin."))
    if len(surface) != 144:
        raise ValueError("Expected 144 surface terms")
    return {
        "surface": choose.SIMPLE + surface,
        "balance": choose.define(names, "induced") + surface,
        "patch": contact + tuple(n for n in surface if n.startswith("skin.patch.")),
        "all": contact + surface,
        "rich": tuple(names),
    }


def trial(q):
    block, how, penalty, limit = q
    m = choose.Trial(block, how, penalty, limit, cap=2000)
    columns = selections(_b.names)[block]
    pred, weights = choose.exercise(_t, _b, m, columns)
    return f"{block}-{how}-{limit}", pred, weights, asdict(m)


def run(kit, root, out, workers):
    global _b, _t
    with Training(kit) as _t:
        _b = vault.assemble(_t, root, [root / "polar", root / "skin"])
        assess.control(_b)
        plans = [
            (key, a, r, n)
            for key in selections(_b.names)
            for a, r, n in (
                ("ridge", 0.14, 5),
                ("duel", 0.1, 5),
                ("inside", 0.055, 9),
                ("duel", 0.1, 9),
            )
        ]
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            results = list(ex.map(trial, plans))
        assess.audit(
            _t,
            _b,
            dict(
                vault=sha(vault.__file__),
                choose=sha(choose.__file__),
                tissue=sha(__file__),
            ),
            out,
            results,
            cap=2000,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "root", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
