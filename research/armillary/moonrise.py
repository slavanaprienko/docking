"""Seal the training-only weights and original decisions for the Moonbow control."""

from argparse import ArgumentParser
from pathlib import Path

from research.tributary.kit import Training, digest, load, sha, write
from . import bluehour, capsule, castor, daybreak, ephemeris, rayleigh, twilight
from .samples import require

JOINT = "space.9.balanced"
CONTROL = {
    "balance": "both.vote.balance.all",
    "residual": "both.vote.agree.residual.all",
    "planes": "both.vote.agree.planes.all",
    "joint": "both.space.9.balanced.density",
}
BUDGET = {"balance": 3883, "residual": 4094, "planes": 4096, "joint": 3968}


def source():
    return {m.__name__: sha(m.__file__) for m in (bluehour, rayleigh, twilight, castor)}


def run(kit, base, out):
    with Training(kit) as t:
        _, _, models, seal = rayleigh.read(t, base)
        ctrl, _, _, previous = castor.read(t, base)
        raw, _ = daybreak.check(t, base, base / "bluehour")
        require(
            raw["inputs"][:2] == [seal, previous]
            and all(raw["models"][name] == BUDGET[k] for k, name in CONTROL.items()),
            "Different training comparison",
        )
        expected = []
        for i, r in enumerate(raw["rows"]):
            q, _ = t.targets.molecule(t.inputs(t.ids[i])[1])
            xyz = capsule.get(base / "bluehour", r)["xyz"]
            require(
                ephemeris.fingerprint(q, xyz[0]) == ctrl["expected"][i],
                "Wrong baseline",
            )
            expected.append(
                {
                    key: ephemeris.fingerprint(q, xyz[raw["names"].index(name)])
                    for key, name in CONTROL.items()
                }
            )
        proof = dict(
            source=sha(__file__),
            modules=source(),
            training=t.provenance(),
            prior=previous,
            control=digest(ctrl),
            predictions=digest(raw),
            weights=seal,
        )
        entry = dict(models=models[JOINT], expected=expected, proof=proof)
        write(out, dict(**entry, sealed=digest(entry)))
        print(len(expected), "controls for", len(CONTROL), "heads", digest(entry))


def read(t, base):
    ctrl, _, _, previous = castor.read(t, base)
    pack = load(base / "moonrise.json")
    stamp = pack.pop("sealed")
    proof = pack["proof"]
    models = pack["models"]
    require(
        proof["source"] == sha(__file__)
        and proof["training"] == t.provenance()
        and proof["modules"] == source()
        and proof["prior"] == previous
        and proof["control"] == digest(ctrl)
        and stamp == digest(pack)
        and len(pack["expected"]) == len(t.ids)
        and all(set(e) == set(CONTROL) for e in pack["expected"])
        and models["count"] == BUDGET["joint"]
        and all(
            models["fits"][str(k)]["training"] == digest(train)
            and len(models["fits"][str(k)]["beta"]) == BUDGET["joint"] - rayleigh.BASE
            for k, (train, _) in enumerate(t.folds, 1)
        ),
        "Changed excluded predictions",
    )
    return models["fits"], pack["expected"], stamp


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
