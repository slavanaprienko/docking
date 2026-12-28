"""Diagnose strain failures on training cases without looking at validation outputs."""

import argparse
from pathlib import Path

import numpy as np
from rdkit import Chem

from docking.tributary.output import positioned
from research.tributary.kit import Training, digest, load, write
from research.tributary.sample import read_case
from research.tributary.audit import require, roster


def proximity(mol, xyz):
    explicit = Chem.AddHs(positioned(mol, xyz), addCoords=True)
    points = explicit.GetConformer().GetPositions()
    n = len(points)
    graph = Chem.GetDistanceMatrix(explicit)
    i, j = np.triu_indices(n, 1)
    d = graph[i, j]
    separate = d >= 4
    torsion = d == 3
    heavy = j < len(xyz)
    dist = np.linalg.norm(points[i] - points[j], axis=1)
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(a.GetAtomicNum()) for a in explicit.GetAtoms()])
    gap = dist / (radii[i] + radii[j])
    return dict(
        heavy3=float(gap[torsion & heavy].min(initial=1.0)),
        heavy4=float(gap[separate & heavy].min(initial=1.0)),
        hydrogen3=float(gap[torsion & ~heavy].min(initial=1.0)),
        hydrogen4=float(gap[separate & ~heavy].min(initial=1.0)),
    )


def inspect(kit, root, scores, method, out):
    with Training(kit) as t:
        m = load(root / "manifest.json")
        data = load(scores / "scores.json")
        proof = load(scores / "manifest.json")
        require(
            m["data"] == proof["data"] == t.provenance()
            and proof["input"] == digest(m)
            and proof["scores"] == digest(data),
            "inconsistent scores",
        )
        rows = roster(t, root, m)
        j = m["names"].index(method)
        examples = []
        for n, (row, r) in enumerate(zip(rows, data, strict=True)):
            i = row["id"]
            require(i == r["id"], "order")
            mol, _ = t.targets.molecule(t.data.read(i, "query.sdf"))
            xyz = read_case(root, row)["xyz"][j]
            val = r["evaluations"][method]
            flag = "internal_energy" in val["failed"]
            examples.append(
                (
                    flag,
                    proximity(mol, xyz),
                    proximity(mol, mol.GetConformer().GetPositions()),
                )
            )
        result = {}
        for flag in (True, False):
            group = [(a, b) for f, a, b in examples if flag == f]
            totals = {}
            for name in group[0][0]:
                x = np.array([[a[name], b[name]] for a, b in group])
                totals[name] = dict(
                    predicted=np.quantile(
                        x[:, 0], [0.05, 0.25, 0.5, 0.75, 0.95]
                    ).tolist(),
                    initial=np.quantile(
                        x[:, 1], [0.05, 0.25, 0.5, 0.75, 0.95]
                    ).tolist(),
                    below={
                        str(k): int((x[:, 0] < k).sum())
                        for k in [0.35, 0.45, 0.55, 0.65, 0.75]
                    },
                )
                print(
                    flag,
                    len(group),
                    name,
                    np.round(totals[name]["predicted"], 3),
                    np.round(totals[name]["initial"], 3),
                )
            result[str(flag)] = dict(n=len(group), stats=totals)
        write(out, dict(input=digest(proof), method=method, totals=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "scores"):
        p.add_argument(n, type=Path)
    p.add_argument("method")
    p.add_argument("out", type=Path)
    inspect(**vars(p.parse_args()))
