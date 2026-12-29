"""Seal a standalone replay and the preselected timing panel for a qualified recipe."""

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import numpy as np

from docking.tributary import output
from research.tributary.kit import Training, digest, sha, write, load
from research.quartz import clock
from research.keystone.validation.freeze import RUNTIME as TRUSS
from docking.saros import require

EXTRA = ("bluehour", "moonbow", "auriga")
WINNER = ("hairspring-gemini", "majority.orc")
HERE = Path(__file__).resolve().parents[2]
SOURCES = sorted(
    {
        "bin/saros",
        "bin/truss",
        *TRUSS,
        *(
            p.relative_to(HERE).as_posix()
            for p in (HERE / "docking/saros").glob("*")
            if p.suffix in (".py", ".cpp")
        ),
    }
)


def source():
    return {name: sha(HERE / name) for name in SOURCES}


def fitted(value):
    if isinstance(value, dict):
        return sum(map(fitted, value.values()))
    if isinstance(value, list):
        return sum(map(fitted, value))
    require(
        type(value) in (float, int) and np.isfinite(value), "Unexpected coefficient"
    )
    return 1


def fold(k, ctrl, parameters):
    f = parameters[str(k)]
    orig = dict(
        energy=dict(
            zip(ctrl["terms"], ctrl["parameters"][str(k)]["score"], strict=True)
        ),
        force=ctrl["parameters"][str(k)]["force"],
        selector=ctrl["parameters"][str(k)]["selector"],
    )
    require(orig == f["model"]["base"], "Inconsistent Truss coefficients")
    merged = dict(
        base=orig,
        motion=f["beta"],
        balance=f["model"]["selector"],
        smooth=f["teacher"],
        kepler=f["kepler"],
    )
    return dict(truss=orig, saros=merged)


def stage(kit, base, choice, out):
    from . import capsule, castor, daybreak, ephemeris, pennant

    decision = load(choice)
    with Training(kit) as t:
        winner = decision["selected"]
        require(
            decision["stage"] == "replay"
            and winner
            and winner == decision["qualified"][0]
            and (winner["study"], winner["method"]) == WINNER
            and winner["gate"]
            and decision["training"] == t.provenance()
            and decision["source"] == sha(pennant.__file__),
            "No candidate to replay",
        )
        expected = pennant.decision(t, base, EXTRA)
        require(digest(expected) == digest(decision), "Different study selection")
        cols, _ = daybreak.check(t, base, base / winner["study"])
        at = cols["names"].index(winner["method"])
        ctrl, params, seal = castor.weights(t, base)
        require(
            cols["control"] == digest(ctrl)
            and cols["models"][winner["method"]] == winner["coefficients"],
            "Unverified candidate",
        )
        out.mkdir(exist_ok=False)
        records = {}
        for k in range(1, 6):
            for method, w in fold(k, ctrl, params).items():
                n = fitted(w)
                require(
                    n == (999 if method == "truss" else winner["coefficients"]),
                    "Incorrect parameter accounting",
                )
                name = f"{k}-{method}.json"
                write(out / name, w)
                records[name] = sha(out / name)
        cases = []
        for i, row in enumerate(cols["rows"]):
            poses = capsule.get(base / winner["study"], row)["xyz"]
            inputs = t.inputs(t.ids[i])
            mol, _ = t.targets.molecule(inputs[1])
            require(
                ephemeris.fingerprint(mol, poses[0]) == ctrl["expected"][i],
                "Truss control changed",
            )
            result = output.as_sdf(mol, poses[at], engine="saros").encode()
            require(row["fold"] == ctrl["member"][i], "Different fold")
            cases.append(
                dict(
                    fold=row["fold"],
                    inputs=[sha256(b).hexdigest() for b in inputs],
                    truss=ctrl["expected"][i],
                    saros=sha256(result).hexdigest(),
                )
            )
        panels = {
            k: [t.ids.index(i) for i in panel] for k, panel in clock.panel(t).items()
        }
        require(
            len(panels["groups"]) == 92
            and len(panels["random"]) == 160
            and len(set().union(*panels.values())) == 250,
            "Different timing sample",
        )
        cfg = dict(
            training=t.provenance(),
            selection=digest(decision),
            candidate=winner,
            predictions=digest(cols),
            base=seal,
            cases=cases,
            panels=panels,
            weights=records,
            source=source(),
            code=sha(__file__),
        )
        write(out / "replay.json", cfg)
        print(digest(cfg), len(cases), len(set().union(*panels.values())))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "choice", "out"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))
