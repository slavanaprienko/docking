"""Capstan measures how pocket contacts constrain translation and rotation.

Each nearby pair contributes a directed spring. Its length derivative for a
rigid motion is the contact normal plus the torque about the ligand center.
The spectrum of the weighted Gram matrix describes soft modes. This local
mechanical model is a geometric descriptor, not a vibrational free energy.
"""

import numpy as np
from scipy.spatial import cKDTree

from docking.refine import physics
from docking.refine.rigid._native import library
from . import clasp, seiche, vang
from .basis import Terms
from .model import Score

CHANNELS = ("packing", "overlap", "dry", "polar", "backbone", "sidechain")
QUANTITIES = (
    "mass",
    "atoms",
    "residues",
    "net",
    "torque",
    "balance",
    "residue_balance",
    "volume",
    "participation",
    "isotropy",
    "softest",
    "second",
    "third",
    "fourth",
    "fifth",
    "stiffest",
)
NAMES = tuple(
    f"capstan.{kind}.{measure}" for kind in CHANNELS for measure in QUANTITIES
)
TAFFRAIL = tuple(
    f"capstan.{kind}.{measure}"
    for kind in CHANNELS
    if kind != "overlap"
    for measure in ("net", "torque", "volume")
)
VANG = tuple(f"vang.{kind}.{name}" for kind in CHANNELS for name in vang.MEASURES)


def layout(names, *, articulated=False, no_wake=False):
    """Return the retained contact terms and the mechanical terms in score order.

    With both solvent and direct surfaces, both outer shells have already
    been replaced. Taffrail keeps their replacements and adds only the
    force imbalance, torque and log-volume of each non-clash channel.
    """
    names = tuple(names)
    groups = {k.split(".", 1)[0] for k in names}
    if groups.intersection({"capstan", "vang"}) or "caravel" not in groups:
        raise ValueError("Expected a contact score without mechanical terms")
    if articulated or no_wake:
        names = tuple(n for n in names if not n.startswith("wake."))
    extra = VANG if articulated else ()
    if {"nacre", "cove"} <= groups:
        return names, TAFFRAIL + extra
    suffix = ".4.90" if groups.intersection({"nacre", "cove"}) else ".6.30"
    kept = tuple(
        n for n in names if not (n.startswith("caravel.") and n.endswith(suffix))
    )
    if len(names) - len(kept) != 108:
        raise ValueError("Incomplete radial shell")
    return kept, NAMES + extra


def active(model):
    return any(k.startswith("capstan.") for k in model.weights)


def articulated(model):
    return any(k.startswith("vang.") for k in model.weights)


def no_wake(model):
    return not any(k.startswith("wake.") for k in model.weights)


def prior(
    model,
    *,
    articulated=False,
    no_wake=False,
    response=None,
    competition=False,
    latch=False,
    cinch=False,
):
    kept, extra = layout(model.weights, articulated=articulated, no_wake=no_wake)
    if response:
        if not no_wake or articulated or extra != TAFFRAIL:
            raise ValueError(
                "Surface response needs both surfaces and the Stays control"
            )
        extra += seiche.names(response)
    if cinch and (competition or latch):
        raise ValueError("Choose one representation of polar contacts")
    if competition or latch or cinch:
        if not no_wake or articulated or response:
            raise ValueError("Clasp requires a mechanical score without Wake")
        extra += clasp.CINCH if cinch else (clasp.LATCH if latch else clasp.NAMES)
    values = {k: model.weights[k] for k in kept}
    return Score("full", True, values | dict.fromkeys(extra, 0.0))


def select(terms, model):
    """Use the shared contact coefficients to nominate poses before the force step."""
    if not active(model):
        return model(terms)
    keys, extra = layout(
        terms.names, articulated=articulated(model), no_wake=no_wake(model)
    )
    response = seiche.active(model)
    if response and (extra != TAFFRAIL or not no_wake(model)):
        raise ValueError("Incorrect bases for surface response")
    if clasp.active(model):
        if not no_wake(model) or articulated(model) or response:
            raise ValueError("Incompatible Clasp score")
        if clasp.compressed(model):
            extra += clasp.CINCH
        else:
            extra += clasp.LATCH if clasp.independent(model) else clasp.NAMES
    if set(model.weights) != set(keys + extra + seiche.names(response)):
        raise ValueError("Incompatible mechanical score")
    weights = np.array([model.weights.get(n, 0.0) for n in terms.names])
    values = np.einsum("ij,j->i", terms.matrix, weights)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite first pass")
    return values


def attach(terms, moments, *, articulated=False, no_wake=False):
    kept, extra = layout(terms.names, articulated=articulated, no_wake=no_wake)
    fields = NAMES + VANG if articulated else NAMES
    if moments.shape != (len(terms.matrix), len(fields)):
        raise ValueError("Unexpected basis dimensions")
    keep = set(kept)
    indices = [i for i, k in enumerate(terms.names) if k in keep]
    if extra != fields:
        moments = moments[:, [fields.index(k) for k in extra]]
    return Terms(
        kept + extra,
        np.column_stack([terms.matrix[:, indices], moments]),
    )


def moments(encoded, graph=None):
    x, rec = encoded.ligand, encoded.protein
    p, n, w = x.shape
    # Rescale the rotational coordinates by the radius of gyration. This
    # avoids measuring a large ligand as rigid just because it has long arms.
    lever = x[:, :, :3] - x[:, :, :3].mean(1, keepdims=True)
    lever /= np.sqrt(np.maximum(1.0, np.square(lever).sum(2).mean(1)))[:, None, None]
    flat = x.reshape(-1, w)
    pairs = cKDTree(flat[:, :3]).sparse_distance_matrix(
        cKDTree(rec[:, :3]), 5.6, output_type="ndarray"
    )
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    a, b = flat[i], rec[j]
    u = (b[:, :3] - a[:, :3]) / np.maximum(d[:, None], 0.01)
    moment = np.cross(lever.reshape(-1, 3)[i], u)
    jac = np.column_stack([u, moment])
    gap = d - a[:, 6] - b[:, 6]
    backbone = np.array(
        [q["name"] in {"N", "O", "C", "CA", "OXT"} for q in encoded.atom_info]
    )[j]
    hydro = (a[:, 7] > 0) & (b[:, 7] > 0)
    hbond = ((a[:, 8] > 0) & (b[:, 9] > 0)) | ((a[:, 9] > 0) & (b[:, 8] > 0))
    direction = (
        (1 + np.einsum("ij,ij->i", u, a[:, 3:6]))
        * (1 - np.einsum("ij,ij->i", u, b[:, 3:6]))
        * 0.25
    )
    coordination = (encoded.p_types[j] == 7) & ((a[:, 9] > 0) | (a[:, 8] > 0))
    packing = np.exp(-0.5 * ((gap - 0.25) / 0.58) ** 2)
    overlap = np.maximum(0.0, -0.15 - gap) ** 2
    polar = (
        hbond * np.clip(direction, 0.0, 1.0) * np.exp(-0.5 * ((d - 2.9) / 0.38) ** 2)
    )
    polar += coordination * np.exp(-0.5 * ((d - 2.15) / 0.3) ** 2)
    polar += np.maximum(0.0, -a[:, 10] * b[:, 10]) * np.exp(
        -0.5 * ((d - 3.1) / 0.85) ** 2
    )
    rows = i // n
    nr = max(1, int(encoded.residues.max()) + 1)
    # Remap only the residue contacts that occur in this batch.
    distinct, dense = np.unique(rows * nr + encoded.residues[j], return_inverse=True)
    receptor_id = dense.ravel()
    group = distinct // nr
    data = []
    internal = None if graph is None else vang.frame(x[:, :, :3], graph)
    responses = []
    for strength in (
        packing,
        overlap,
        hydro * packing,
        polar,
        packing * backbone,
        packing * ~backbone,
    ):
        valid = strength > 1e-8
        weights = strength[valid]
        ids = rows[valid]
        directions = jac[valid].T
        if internal is not None:
            responses.append(vang.response(internal, i[valid], u[valid], weights))

        def total(values):
            return np.bincount(ids, weights=values, minlength=p)

        mass = total(weights)
        scale = np.maximum(mass, 1e-7)
        gram = np.empty((p, 6, 6))
        for k in range(6):
            force = weights * directions[k]
            for other in range(k + 1):
                gram[:, k, other] = gram[:, other, k] = (
                    total(force * directions[other]) / n
                )
        spectrum = np.maximum(0.0, np.linalg.eigvalsh(gram))
        trace = spectrum.sum(1)
        normalized = spectrum / np.maximum(trace[:, None], 1e-7)
        resultant = np.stack([total(weights * axis) for axis in directions], axis=1)
        net = np.linalg.norm(resultant[:, :3], axis=1)
        torque = np.linalg.norm(resultant[:, 3:], axis=1)
        atom = np.bincount(i[valid], weights=weights, minlength=p * n).reshape(p, n)
        residue = np.bincount(receptor_id[valid], weights=weights, minlength=len(group))
        spread = np.bincount(group, weights=-np.expm1(-residue), minlength=p)
        concentrated = np.bincount(group, weights=residue**2, minlength=p)
        columns = [
            np.log1p(mass / n),
            (-np.expm1(-atom)).mean(1),
            np.log1p(spread),
            net / scale,
            torque / scale,
            (mass - net) / n,
            concentrated / scale**2,
            np.log1p(6 * spectrum).sum(1),
            trace**2 / np.maximum(np.square(spectrum).sum(1), 1e-7),
            np.exp(np.log(1e-7 + normalized).mean(1)) - 1e-7,
            *np.sqrt(normalized).T,
        ]
        data.extend(columns)
    result = np.column_stack(data).astype(np.float32)
    if result.shape != (p, len(NAMES)) or not np.isfinite(result).all():
        raise ValueError("Invalid contact mechanics")
    return np.column_stack([result, *responses]) if responses else result


def measure(case, xyz, *, articulated=False):
    return moments(
        physics.encode(
            case.receptor,
            case.ligand,
            case.names,
            xyz,
            native=library(),
            chain=case.chain,
        ),
        case.graph if articulated else None,
    )
