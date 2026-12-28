"""Use surface patches on every pose and compare expanded empirical energies.

The larger controls disaggregate element pair classes, add residue counts, or
allow a saturating response. All variants see the same input and raw poses.
"""

from pathlib import Path
import argparse
import numpy as np
from docking.rapids import cairn, sounding, sluice
from docking.tributary import observables, eddy, chemistry
from research.tributary import flint
from research.tributary.kit import Training, load, sha, write, digest
from research.tributary.sample import run_jobs, packet, read_case
from research.rapids import current, loom, course
from research.quartz import pools
from . import anchor, library, views

FAMILIES = ("polar", "skin")


def schema(terms, extended):
    core = sounding.names()
    if len(terms) != 236 or len(set(terms)) != 236:
        raise ValueError("Unexpected descriptors")
    brief = [s for s in terms if s.startswith("skin.")]
    both = core + terms
    paths = {
        "surface": (core + brief, 0.03, 1),
        "shell": (both, 0.03, 1),
        "shell-tight": (both, 0.01, 1),
        "shell-soft": (both, 0.10, 1),
        "shell-close": (both, 0.03, 2),
        "shell-wide": (both, 0.03, 3),
        "cover": (
            core + [k for k in terms if k.startswith(("polar.", "skin."))],
            0.03,
            1,
        ),
    }
    names = both.copy()
    if extended:
        full = observables.names()
        more = ["fine." + s for s in full if s.startswith(("pair.", "residue."))]
        names += more
        saturate = ["asinh." + s for s in both[:112] + terms]
        names += saturate
        relative = ["scaled." + s for s in both[:112] + terms]
        names += relative
        explicit = [
            s for s in names if s in full or s in terms or s.startswith("fine.")
        ]
        if len(explicit) != len(full) + len(terms):
            raise ValueError("Reduced and full pair keys collided")
        omit = [s for s in explicit if not s.startswith("fine.residue.")]
        paths = {
            "fine": (omit, 0.03, 1),
            "residues": (explicit, 0.03, 1),
            "saturate": (both + saturate, 0.05, 1),
            "relative": (both + relative, 0.05, 1),
            "rich": (both + saturate + relative, 0.08, 1),
            "rich-fine": (omit + saturate + relative, 0.08, 1),
        }
    if len(set(names)) != len(names):
        raise ValueError("Duplicate features")
    take = {k: i for i, k in enumerate(names)}
    specs = {
        key: dict(
            columns=[take[s] for s in cols],
            penalty=p,
            loss=y,
            parameters=306 + len(cols),
        )
        for key, (cols, p, y) in paths.items()
    }
    if max(v["parameters"] for v in specs.values()) > (2000 if extended else 999):
        raise ValueError("Budget exceeded")
    return names, specs


def design(x, extra, extended):
    base = cairn.reduce_pairs(x)
    if not extended:
        return np.column_stack((base, extra))
    fine = x[
        :,
        [
            j
            for j, k in enumerate(observables.names())
            if k.startswith(("pair.", "residue."))
        ],
    ]
    shell = np.column_stack((base[:, :112], extra))
    scaled = (shell - shell.mean(0)) / np.sqrt(0.04 + shell.var(0))
    return np.column_stack((base, extra, fine, np.arcsinh(shell), scaled))


def equations(t, root, extended):
    records, search = loom.data(t, root / "reach", False)
    labels, rows, proof = library.extra(t, root, "reach", FAMILIES)
    names, specs = schema(labels, extended)
    tasks = dict(zip(t.ids, rows, strict=True))

    def row(i):
        r = records[i]
        extra = library.read(i, tasks[i])
        x = design(r.x, extra, extended)
        if x.shape != (len(r.x), len(names)) or not np.isfinite(x).all():
            raise ValueError("Inconsistent raw input")
        return current.preference(r, x, r.measured)

    print("Fitting", len(names), "measurements", len(t.ids), "cases", flush=True)
    eq = current.fold_equations(t, row, len(names))
    return eq, names, specs, dict(terms=proof, search=search)


def train(kit, root, fit, extended):
    with Training(kit) as t:
        eq, names, specs, info = equations(t, root, extended)
        models = {}
        for k, (allowed, check) in enumerate(t.folds, 1):
            gram, rhs = eq[k]
            coeff = {}
            for name, s in specs.items():
                w = flint.solve_score(
                    (gram, rhs[:, s["loss"]]), s["penalty"], s["columns"]
                )
                coeff[name] = w[s["columns"]].tolist()
            models[str(k)] = dict(fit=digest(allowed), check=digest(check), coeff=coeff)
        write(
            fit,
            dict(
                data=t.provenance(),
                inputs=info,
                names=names,
                specs=specs,
                extended=extended,
                models=models,
                source=sha(__file__),
            ),
        )
        print("Fitted", [(n, s["parameters"]) for n, s in specs.items()], flush=True)


def verified(t, root, fit, meta):
    record = load(fit)
    tables = []
    stamps = {}
    for name in pools.POOLS:
        terms, rows, stamps[name] = library.extra(t, root, name, FAMILIES)
        names, spec = schema(terms, record["extended"])
        if record["names"] != names or spec != record["specs"]:
            raise ValueError("Different variables")
        tables.append(rows)
    if (
        record["data"] != t.provenance()
        or record["source"] != sha(__file__)
        or record["inputs"]["terms"] != stamps["reach"]
        or record["inputs"]["search"]["pool"] != meta["pools"]["reach"]["search"]
    ):
        raise ValueError("Changed training data")
    weights = {}
    for k, (allowed, check) in enumerate(t.folds, 1):
        field = record["models"][str(k)]
        if (
            field["fit"] != digest(allowed)
            or field["check"] != digest(check)
            or set(field["coeff"]) != set(spec)
        ):
            raise ValueError("Incorrect fold model")
        weights[k] = {}
        for name, s in spec.items():
            x = np.array(field["coeff"][name])
            if x.shape != (len(s["columns"]),) or not np.isfinite(x).all():
                raise ValueError("Bad score")
            w = np.zeros(len(names))
            w[s["columns"]] = x
            weights[k][name] = w
    return (
        weights,
        list(zip(*tables, strict=True)),
        dict(
            extended=record["extended"],
            parameters={n: s["parameters"] for n, s in spec.items()},
            inputs=stamps,
            fit=digest(record),
        ),
    )


def assemble(req, addons, extended):
    system = chemistry.prepare(*packet(req.kit).inputs(req.key))
    xyz = []
    measured = []
    extra = []
    for (name, pose, feat), add in zip(req.heads, addons, strict=True):
        if (
            pose["id"] != req.key
            or feat["id"] != req.key
            or feat["pool_sha256"] != pose["sha256"]
        ):
            raise ValueError("Unmatched search")
        xyz.append(read_case(req.root / name, pose)["xyz"])
        measured.append(read_case(req.root / (name + "-x"), feat)["x"])
        extra.append(library.read(req.key, add))
    return (
        system,
        np.concatenate(xyz),
        design(np.concatenate(measured), np.concatenate(extra), extended),
    )


def predict(job):
    req, addons, models, extended, out = job
    s, xyz, x = assemble(req, addons, extended)
    g = sluice.Clearance(s)
    f = eddy.Field(s)
    seq = [views.control(s, xyz, np.ascontiguousarray(x[:, :373]), req, f, g)]
    for w in models.values():
        seq.append(views.focus(s, xyz, x @ w, f, g, req.force, "density"))
    return course.save(g, out, req.key, req.fold, np.stack(seq))


def run(kit, root, fit, out, workers):
    with Training(kit) as t:
        req, meta = anchor.roster(t, root)
        weights, tables, stamp = verified(t, root, fit, meta)
        out.mkdir(exist_ok=False)
        jobs = [
            (r, a, weights[r.fold], stamp["extended"], out)
            for r, a in zip(req, tables, strict=True)
        ]
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                **stamp,
                source=sha(__file__),
                names=["jade", *weights[1]],
                placement=sha(views.__file__),
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("kit", "root", "fit"):
        p.add_argument(col, type=Path)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.place:
        run(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit, a.extended)
