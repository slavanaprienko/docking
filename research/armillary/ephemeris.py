"""Reconstruct only Truss training-fold controls from the signed-off development record.

Store the exact first-pose byte digests, never the validation or release fit.
The archived symmetric distances from the original Reach calculation are used
only in a separate fitting step, after prediction checksums are committed.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from docking.keystone import truss, graft
from docking.tributary.output import as_sdf
from research.keystone import motif, fanfare, lattice, truss as experiment
from research.rapids.current import registered
from research.tributary.sample import read_jobs
from research.tributary.kit import Training, digest, load, sha, write
from .samples import read, require


def fingerprint(mol, point):
    data = as_sdf(mol, point, engine="keystone").encode()
    return hashlib.sha256(data).hexdigest()


def verify(t, packet):
    require(packet["data"] == t.provenance(), "Wrong training data")
    require(
        len(packet["terms"]) == 609 and len(set(packet["terms"])) == 609,
        "Bad Truss schema",
    )
    member = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
    require(
        packet["member"] == [member[i] for i in t.ids]
        and len(packet["expected"]) == len(t.ids),
        "Wrong check rows",
    )
    for k, (fit, check) in enumerate(t.folds, 1):
        m = packet["parameters"][str(k)]
        require(
            m["fit"] == digest(fit)
            and m["check"] == digest(check)
            and len(m["score"]) == 609
            and len(m["force"]) == 306
            and len(m["selector"]) == 84,
            "Unexpected control folds",
        )
        stamp = dict(
            energy=dict(zip(packet["terms"], m["score"], strict=True)),
            force=m["force"],
            selector=m["selector"],
        )
        require(
            digest(stamp) == packet["digests"][f"truss/{k}"], "Changed Truss control"
        )


def generate(kit, jade, root, provenance, cache, out):
    out.mkdir(exist_ok=False)
    with Training(kit) as t:
        s = read(t, cache)
        proof = load(provenance / "clocktruss.json")
        bundle = load(provenance / "truss-fit.json")
        base, stamps = motif.folds(t, jade, surface=root / "shoal-fit.json")
        voters, _ = fanfare.selectors(t, root)
        controls = load(root / "truss" / "manifest.json")
        require(
            controls["models"]
            == dict(
                score=digest(bundle),
                motion=stamps,
                selector=fanfare.FITS,
                method=sha(truss.__file__),
                evaluator=sha(graft.__file__),
            )
            and controls["source"] == sha(experiment.__file__)
            and proof["data"] == bundle["data"] == controls["data"] == t.provenance()
            and bundle["mode"] == "folds"
            and bundle["source"] == sha(experiment.__file__)
            and bundle["method"] == sha(truss.__file__),
            "Truss control changed",
        )
        terms = bundle["terms"]
        params = {}
        inner, _, ledger = lattice.verified(t, root)
        for k in range(1, 6):
            m = bundle["models"][str(k)]
            sel, limit = voters[k]["mixed"]
            require(limit == 5, "Unexpected number of orientations")
            params[str(k)] = dict(**m, force=base[k][1].tolist(), selector=sel)
        expected = []
        for key, block in zip(t.ids, s.check, strict=True):
            mol, _ = t.targets.molecule(t.inputs(key)[1])
            idx = s.row[block, 18]
            require(idx >= 0, "Missing Truss prediction")
            expected.append(
                fingerprint(mol, s.positions[s.offset[idx] : s.offset[idx + 1]])
            )
        reach = read_jobs(provenance / "reach")
        require(
            digest([row["sha256"] for row in reach]) == bundle["targets"]["coordinates"]
            and [r["id"] for r in reach] == t.ids,
            "Wrong Reach cases",
        )
        packet = dict(
            data=t.provenance(),
            terms=terms,
            parameters=params,
            member=s.fold[s.check].tolist(),
            expected=expected,
            reach=[row["sha256"] for row in reach],
            digests={
                k: v for k, v in proof["models"].items() if k.startswith("truss/")
            },
            source=sha(__file__),
            control=digest(controls),
            cache=digest(s.certificate),
        )
        verify(t, packet)
        write(out / "control.json", packet)
        write(
            out / "motion.json",
            dict(
                data=t.provenance(),
                ledger=ledger,
                control=digest(packet),
                inner={f"{a}+{b}": m[1].tolist() for (a, b), m in inner.items()},
            ),
        )
        distances, meta = registered(t, provenance / "reach")
        require(meta == bundle["targets"]["registered"], "Wrong reach registration")
        lengths = [len(distances[i]) for i in t.ids]
        np.savez(
            out / "registered.npz",
            d=np.concatenate([distances[i] for i in t.ids]),
            offset=np.r_[0, np.cumsum(lengths)],
        )
        write(
            out / "registered.json",
            dict(
                data=t.provenance(),
                meta=meta,
                control=digest(packet),
                sha256=sha(out / "registered.npz"),
            ),
        )
        print(
            "Verified",
            len(expected),
            "predictions,",
            sum(lengths),
            "registered distances,",
            len(inner),
            "inner fits",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "jade", "root", "provenance", "cache", "out"):
        p.add_argument(key, type=Path)
    generate(**vars(p.parse_args()))
