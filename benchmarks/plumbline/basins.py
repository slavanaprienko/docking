"""Compare basin free energies on the external validation accessions only."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

import gemmi

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.plumbline.basins import Basins, Rule
from docking.plumbline.model import Score
from .generate import roster
from .extend import specification
from .validate import metric, read

import numpy as np

RULES = {
    "base": Rule(fraction=0.0),
    "basin": Rule(),
    "sharp": Rule(temperature=0.55),
    "smooth": Rule(temperature=1.6),
    "area": Rule(attenuation=0.0),
    "equal": Rule(attenuation=1.0),
    "mode": Rule(fraction=0.85),
    "minor": Rule(fraction=0.25),
    "diffuse": Rule(width=2.3),
    "narrow": Rule(width=0.85),
    "medoid": Rule(fraction=1.0, temperature=0.7),
}


def rank(row, *, root, spec, model):
    data = read(root, row, spec)
    if data is None:
        return row, None
    terms, rmsd, _ = data
    path = root / "ligands" / (row["pair"].split("__")[0] + ".cif")
    graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])
    with np.load(root / "pools" / (row["pair"] + ".npz")) as z:
        context = Basins(z["poses_A"], model(terms), limit=128, graph=graph)
    return row, {name: float(rmsd[context.free_energy(rule).argmax()]) for name, rule in RULES.items()}


def main(args):
    spec = specification(args.root, tuple(args.add))
    model = Score.load(args.model)
    rows = [r for r in roster()[: args.limit] if r["split"] == "valid"]
    fn = partial(rank, root=args.root, spec=spec, model=model)
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(fn, rows))
    summary = metric(records, RULES)
    for key in RULES:
        print(
            key,
            *(summary[task]["scores"][key]["correct"] for task in summary),
            summary["all"]["scores"][key]["per_protein"],
        )
    args.output.write_text(
        json.dumps(dict(geometry=summary, rules={k: asdict(v) for k, v in RULES.items()}, rows=records))
        + "\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--add", nargs="+", default=[])
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())
