"""Fit the single qualified recipe after a complete replay of its training folds."""

from argparse import ArgumentParser
from pathlib import Path
from dataclasses import replace
import json
import platform
import numpy as np
import scipy

from research.tributary.kit import Training, digest, sha, write, load
from . import astrometry, telescope, audit, pendulum, sandglass
from .samples import require

from . import ballast, sextile, verify, zodiac

MODULES = (
    astrometry,
    ballast,
    telescope,
    sandglass,
    pendulum,
    pendulum.fit,
    sextile,
    verify,
    zodiac,
    sextile.bezel,
    sextile.kepler,
    sextile.pleiades,
)

HERE = Path(__file__).resolve().parents[2]


def verified(kit, folder, evidence):
    plan = load(folder / "replay.json")
    decision = load(Path(__file__).with_name("evidence") / "selection.json")
    proof = load(evidence / "verified.json")
    record = load(evidence / "start.json")
    require(
        plan["training"] == decision["training"] == kit.provenance()
        and plan["selection"] == digest(decision)
        and plan["candidate"] == decision["selected"] == decision["qualified"][0]
        and decision["stage"] == "replay"
        and plan["candidate"]["gate"]
        and audit.audit(Path(__file__).with_name("evidence"))["selected"]
        == list(telescope.WINNER)
        and telescope.source() == plan["source"]
        and plan["code"] == sha(telescope.__file__)
        and proof["input"] == digest(plan)
        and proof["source"] == sha(astrometry.__file__)
        and all(proof[k] == v for k, v in record.items())
        and not proof["smoke"]
        and proof["outputs"] == sha(evidence / "progress.jsonl")
        and (proof["cases"], proof["comparisons"], proof["threads"], proof["replayed"])
        == (4469, 250, 1, 4719),
        "Incomplete replay",
    )
    for name, fingerprint in plan["weights"].items():
        require(sha(folder / name) == fingerprint, "Altered fold weights")
    panels = {
        k: [kit.ids.index(i) for i in panel]
        for k, panel in telescope.clock.panel(kit).items()
    }
    require(panels == plan["panels"], "Different timing sample")
    matched = set().union(*panels.values())
    expected = {(i, "saros") for i in range(len(kit.ids))} | {
        (i, "truss") for i in matched
    }
    rows = [
        json.loads(r) for r in (evidence / "progress.jsonl").read_text().splitlines()
    ]
    times = astrometry.validate(plan, rows, expected)
    require(
        len(times) == len(expected) == 4719
        and astrometry.summary(times, panels) == proof["timings"],
        "Replay count changed",
    )
    return plan, proof, decision


def base(t, work, replay):
    """Read the fresh fit and use the earlier Truss checksum as a control."""
    prior = load(HERE / "research/keystone/evidence/training.json")
    path = work / "base-fit/base.json"
    model = load(path)
    receipt = load(work / "base-fit/shared.json")
    require(
        receipt["sha256"] == prior["sha256"] == sha(path)
        and receipt["candidate"] == prior["candidate"] == digest(model)
        and receipt["training"] == prior["training"] == t.provenance()
        and receipt["source"] == sha(ballast.__file__)
        and receipt["table"] == digest(load(work / "ballast/manifest.json"))
        and receipt["replay"] == digest(replay)
        and receipt["selector_lists"] == len(t.ids)
        and receipt["settings"] == prior["selector"]
        and receipt["force_examples"] == prior["force_examples"]
        and telescope.fitted(model) == 999,
        "Shared fit differs from the original training calculation",
    )
    for module, checksum in receipt["code"].items():
        require(
            sha(HERE / (module.replace(".", "/") + ".py")) == checksum,
            "Different shared fitting procedure",
        )
    return model, digest(prior), receipt


def train(t, work, control):
    s, x, raw, _, stamp = sextile.data(t, work)
    rows = s.check
    require(
        np.array_equal(s.case[rows], np.arange(len(t.ids))) and np.all(s.held[rows]),
        "Expected a single excluded prediction for each query",
    )
    hit, _, truss = verify.verdicts(t, s, work, control)
    require(int(truss.sum()) == 2134 + 706, "Unrecognized Truss control")
    grid = s.grid[rows]
    valid = grid >= 0
    before = np.full(len(s.y), -1, dtype=np.int8)
    before[grid[valid]] = hit[valid]
    d, y, labels = zodiac.read(work, s, check=True)
    fitted = sextile.coefficients(
        replace(s, d=d, y=y), x, raw, before, rows, third=True
    )
    weights = {k: fitted[k].tolist() for k in ("balance", "smooth", "kepler")}
    return weights, dict(
        features=digest(stamp),
        corrected=labels,
        observations=len(rows),
        old=digest(hit.tolist()),
    )


def run(kit, work, stage, replay, output, control=None):
    with Training(kit) as t:
        plan, receipt, decision = verified(t, stage, replay)
        print("Selected and replayed", telescope.WINNER, flush=True)
        truss, prior, shared = base(t, work, receipt)
        moments, motion = sandglass.read(t, work)
        beta = pendulum.fit.fit(moments, pendulum.RIDGE)
        weights, inputs = train(t, work, control)
        all_weights = dict(base=truss, motion=beta.tolist(), **weights)
        count = telescope.fitted(all_weights)
        require(
            count == plan["candidate"]["coefficients"] <= 4096,
            "Different parameter count",
        )
        output.mkdir(exist_ok=False)
        path = output / "model.json"
        write(path, all_weights)
        evidence = dict(
            candidate=digest(all_weights),
            sha256=sha(path),
            coefficients={k: telescope.fitted(v) for k, v in all_weights.items()},
            total=count,
            selected=plan["candidate"],
            training=t.provenance(),
            replay=digest(receipt),
            selection=digest(decision),
            inputs=dict(base=prior, refit=shared, motion=motion, **inputs),
            source=sha(__file__),
            code={**shared["code"], **{m.__name__: sha(m.__file__) for m in MODULES}},
            platform=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                architecture=platform.machine(),
            ),
        )
        write(output / "training.json", evidence)
        write(output / "source.json", plan["source"])
        write(output / "replay.json", receipt)
        print(evidence["coefficients"], count, sha(path))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "work", "stage", "replay", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--control", type=Path, required=True)
    run(**vars(p.parse_args()))
