"""Refit parts of Nacre on identical training candidates, then rank unseen proteins.

Every fit sees the same 96 training slots per ligand. All slots are chosen
once with the same initial Nacre equation, including for models which later
discard the box and search terms. No fitted weights are reused. At validation
time each model ranks every pose in the same pool with no coordinate changes.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from docking.plumbline.model import Score
from .calibration import evaluate, subset
from .extend import specification
from .fit import data, fit
from .generate import ROSTER, roster
from .validate import metric

EXTRAS = ("wake", "caravel", "nacre")
PROXY = {"native", "shape", "box", "wake"}
BASE = {"pair", "angular", "polar", "burial", "local", "peak", "site", "min"}
MEASURED = BASE | {"caravel", "nacre"}


def partitions(names):
    """Specify the groups positively so a new input cannot silently join a fit."""
    groups = {
        "context": PROXY,
        "contact": BASE,
        "contact_surface": BASE | {"nacre"},
        "contact_shell": BASE | {"caravel"},
        "physical": MEASURED,
        "no_surface": (MEASURED | PROXY) - {"nacre"},
        "no_vote_signal": (MEASURED | PROXY) - {"wake"},
        "no_box_signal": (MEASURED | PROXY) - {"box"},
        "all": MEASURED | PROXY,
    }
    columns = {
        tag: tuple(k for k in names if k.partition(".")[0] in parts)
        for tag, parts in groups.items()
    }
    if (
        columns["all"] != tuple(names)
        or len(set(names)) != len(names)
        or tuple(map(len, columns.values()))
        != (58, 355, 451, 751, 847, 809, 859, 898, 905)
    ):
        raise ValueError("Expected Nacre's original 905 measurements")
    return columns


def train(args, spec):
    config = json.loads(args.reference.with_suffix(".run.json").read_bytes())
    reference = Score.load(args.reference)
    digest = sha256(args.prior.read_bytes()).hexdigest()
    if (
        digest != config["hard_negative_prior"]
        or config["registered"] != ROSTER
        or tuple(config["additions"]) != EXTRAS
        or tuple(reference.weights) != spec["names"]
        or config["count"] != 96
        or config["limit"] != 10000
    ):
        raise ValueError("Expected the registered Nacre fit and its mining prior")
    batch = data(args.root, 10000, 96, args.workers, Score.load(args.prior), EXTRAS)
    selection = sha256("\n".join(r["pair"] for r in batch.rows).encode()).hexdigest()
    if selection != config["selection"] or len(batch) != config["train"]:
        raise ValueError("Training set changed")
    equations, records = {}, {}
    for name, columns in partitions(batch.names).items():
        if name == "all":
            model = reference
            report = {"source": sha256(args.reference.read_bytes()).hexdigest()}
        else:
            section = subset(batch, len(batch), columns)
            model, report = fit(section, "full", **config["options"], consume=True)
            del section
        if tuple(model.weights) != columns:
            raise ValueError("Refit changed the physical measurements")
        equations[name] = (
            np.array(list(model.weights.values())),
            None if name == "all" else [batch.names.index(k) for k in columns],
        )
        records[name] = dict(weights=model.weights, **report)
        print(name, len(columns), report.get("seconds", "frozen"), flush=True)
    return equations, dict(parent=config, fits=records)


def export_jetty(saved, out):
    """Export the refit that ranks each candidate without a pose-agreement term."""
    parent = saved["parent"]
    record = saved["fits"]["no_vote_signal"].copy()
    weights = record.pop("weights")
    names = tuple(saved["fits"]["all"]["weights"])
    if (
        tuple(weights) != partitions(names)["no_vote_signal"]
        or record["parameters"] != 859
    ):
        raise ValueError("Jetty requires the complete set of 859 terms")
    # The initial 905-term equation was used only to select training cases'
    # candidate subsets. Save its digest, but request no Wake data at inference.
    options = dict(parent, additions=["caravel", "nacre"], **record)
    Score("full", True, weights).save(out / "jetty.json")
    (out / "jetty.run.json").write_text(
        json.dumps(options, indent=2, allow_nan=False) + "\n"
    )


def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    spec = specification(args.root, EXTRAS)
    with threadpool_limits(args.threads):
        equations, saved = train(args, spec)
    model = args.out / "fits.json"
    model.write_text(json.dumps(saved, allow_nan=False) + "\n")
    export_jetty(saved, args.out)
    digest = sha256(model.read_bytes()).hexdigest()
    print("Frozen", digest, flush=True)
    rows = [r for r in roster() if r["split"] == "valid"]
    job = partial(evaluate, root=args.root, spec=spec, equations=equations)
    with threadpool_limits(1), ThreadPoolExecutor(args.workers) as pool:
        observations = list(pool.map(job, rows))
    if sha256(model.read_bytes()).hexdigest() != digest:
        raise ValueError("Refits changed during validation")
    scores = metric(observations, ["native", "pool", *equations])
    for key, stats in scores["all"]["scores"].items():
        print(key, stats["correct"], stats["per_protein"], flush=True)
    (args.out / "decompose.json").write_text(
        json.dumps(
            dict(rows=observations, geometry=scores, identity=digest), allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=6)
    run(p.parse_args())
