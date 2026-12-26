"""Compute the analytical terms requested by a score and select candidate modes."""

import numpy as np

from .basins import Basins, Rule
from .basis import Terms, preliminary, complete
from .catenary import strain
from .model import CAP
from .spindrift import Drift, move
from .sounding import contrast
from .wake import agreement
from .undertow import CURRENTS

# Chosen on external validation only. The 6 settings count against the same
# budget as the fitted coefficients whenever basin integration is enabled.
BASIN = Rule(attenuation=1.0)
RULES = {
    "equal": BASIN,
    "mode": Rule(fraction=0.85),
    "medoid": Rule(fraction=1.0, temperature=0.7),
}


def rule(basin):
    if basin is True:
        return BASIN
    if basin in RULES:
        return RULES[basin]
    raise ValueError("Unknown basin weighting")


def expanded(base, model, graph, pool):
    """Join complete families. Refuse a missing, duplicated or unknown term."""
    groups = {name.split(".", 1)[0] for name in model.weights}
    parts = [base]
    if groups.intersection({"torsion", "self"}):
        parts.append(strain(graph, pool["poses_A"]))
    if "sounding" in groups:
        parts.append(contrast(base))
    if "wake" in groups:
        parts.append(agreement(graph, pool["poses_A"], pool["native_energy"]))
    if len(parts) == 1:
        return base
    names = tuple(n for part in parts for n in part.names)
    if len(set(names)) != len(names):
        raise ValueError("Repeated term in energy equation")
    return Terms(names, np.column_stack([part.matrix for part in parts]))


def _fairway_terms(case, pool, model, limit):
    """Reuse the pair potentials for early selection. Preserve full-pool normalizations."""
    if model.family != "full" or not model.use_box or not 1 <= limit <= 4096:
        raise ValueError(
            "Fairway requires a box-aware full score and a positive shortlist"
        )
    groups = {key.split(".", 1)[0] for key in model.weights}
    if groups.intersection(
        {"fathom", "sounding", "self", "torsion", "nacre", "cove", "littoral"}
    ):
        raise ValueError("Score not supported by the contact shortlist")
    components = preliminary(
        case.receptor, case.ligand, pool, case.center, case.size, chain=case.chain
    )
    terms = {**components[0], **components[1]}
    if not set(terms).issubset(model.weights):
        raise ValueError("Incomplete pair energy")
    first = np.column_stack(tuple(terms.values())).astype(np.float32)
    values = np.einsum(
        "ij,j->i", first, np.array([model.weights[name] for name in terms], np.float64)
    )
    selected = np.sort(np.argsort(-values, kind="stable")[:limit])
    full = complete(
        case.receptor,
        case.ligand,
        pool,
        components,
        ids=selected,
        chain=case.chain,
        caravel="caravel" in groups,
    )
    if "wake" in groups:
        # Keep the original energy minima, even if the first pass discarded them.
        energy = pool["native_energy"]
        needed = np.union1d(selected, np.argsort(energy, kind="stable")[:48])
        signal = agreement(case.graph, pool["poses_A"][needed], energy[needed])
        full = Terms(
            full.names + signal.names,
            np.column_stack(
                [full.matrix, signal.matrix[np.searchsorted(needed, selected)]]
            ),
        )
    return selected, full


def fairway(case, pool, model, limit):
    selected, terms = _fairway_terms(case, pool, model, limit)
    return selected, model(terms)


def parameter_count(
    model,
    *,
    basin=False,
    force=None,
    drift=False,
    shortlist=None,
    current=None,
    fraction=None,
    strain_guard=False,
    cofactors=False,
    repeats=None,
    coverage=None,
):
    count = len(model.weights) + (len(vars(rule(basin))) if basin else 0)
    if any(k.startswith("meniscus.") for k in model.weights) and not any(
        k.startswith("cove.") for k in model.weights
    ):
        raise ValueError("Meniscus requires the direct surface calculation")
    if any(key.startswith("nacre.") for key in model.weights):
        from .nacre import Solvent

        count += len(vars(Solvent()))
    if any(key.startswith("cove.") for key in model.weights):
        from .cove import Contour

        count += len(vars(Contour()))
    if any(key.startswith("littoral.") for key in model.weights):
        from .littoral import Bridge

        count += len(vars(Bridge()))
    if type(strain_guard) is not bool:
        raise ValueError("Invalid strain guard")
    count += int(strain_guard)
    if type(cofactors) is not bool:
        raise ValueError("Invalid cofactor policy")
    if cofactors:
        from .bollard import Wall

        count += len(vars(Wall()))
    if force is not None:
        count += len(force.weights)
    if drift:
        if not basin or force is None:
            raise ValueError(
                "Spindrift requires both neighborhood voting and contact forces"
            )
        count += len(vars(Drift()))
    if shortlist is not None:
        if type(shortlist) is not int or not 1 <= shortlist <= 4096:
            raise ValueError("Shortlist size must be between 1 and 4096")
        count += 1
    if current is not None:
        if current not in CURRENTS or force is None:
            raise ValueError("Unknown current or missing contact field")
        count += len(vars(CURRENTS[current]))
    if fraction is not None:
        if (
            fraction not in (0.0, 0.5, 1.0)
            or not basin
            or force is None
            or shortlist is not None
        ):
            raise ValueError(
                "Contact blending needs a full population, voting and force correction"
            )
        count += 1
    if repeats is not None or coverage is not None:
        if (
            current != "unbiased"
            or basin != "mode"
            or not drift
            or fraction is not None
            or shortlist is not None
        ):
            raise ValueError("This policy requires the full three-grid vote")
    if repeats is not None:
        from .archipelago import protocol

        count += len(protocol(repeats))
    if coverage is not None:
        from .weir import protocol as coverage_policy

        count += len(coverage_policy(coverage))
    if count > CAP:
        raise ValueError(
            "Scoring, forces and basin settings exceed the parameter budget"
        )
    return count


def adjust(
    case,
    pool,
    model,
    force,
    *,
    modes,
    basin,
    steps,
    flexible,
    drift,
    shortlist=None,
    logbook=None,
    population=None,
    trace=None,
    coverage=None,
):
    """Rank unmodified coordinates and apply corrections once to the chosen modes."""
    from .engine import diverse

    obstacles = getattr(case, "obstacles", None)
    parameter_count(
        model,
        basin=basin,
        force=force,
        drift=drift,
        shortlist=shortlist,
        cofactors=obstacles is not None,
        current="unbiased" if coverage else None,
        coverage=coverage,
    )
    xyz = pool["poses_A"]
    if shortlist is not None:
        kept, terms = _fairway_terms(case, pool, model, shortlist)
        xyz = xyz[kept]
    else:
        kept = np.arange(len(xyz))
        terms = expanded(case.features(pool, model), model, case.graph, pool)
    values = model(terms)
    if obstacles is not None:
        values -= obstacles.penalty(case.graph, xyz)
    if coverage:
        from .weir import Ballot

        policy = rule(basin)
        ballot = Ballot.choose(
            case.graph, xyz, values, policy, spread=coverage == "weir"
        )
        voters = ballot.ids
        # A deferred pose can enter only as a fallback when there are too
        # few distinct nominees. Keep its score below the voting population.
        scores = np.minimum(values, np.nextafter(ballot.levels.min(), -np.inf))
        scores[voters] = ballot.levels
    elif basin:
        policy = rule(basin)
        neighborhood = Basins(xyz, values, graph=case.graph, limit=policy.limit)
        voters = neighborhood.ids
        scores = neighborhood.free_energy(policy)
    else:
        scores = values
    ids = ballot.compass[:modes] if coverage else diverse(xyz, scores, modes)
    if logbook is not None:
        from .logbook import explain

        logbook.update(
            explain(
                model,
                terms,
                kept,
                ids,
                values,
                scores,
                policy=policy if basin else None,
            )
        )
    if trace is not None:
        if not basin or not drift:
            raise ValueError("A vote trace requires voting and coordinate averaging")
        keep = voters
        trace.append((terms.names, terms.matrix[keep], values[keep]))
    del terms
    if force is None:
        return xyz, ids, scores, kept
    pick = np.unique(np.r_[voters, ids]) if drift else ids
    if population is not None and drift:
        initial = np.asarray(xyz[voters], dtype=np.float64)
    xyz = case.correct(xyz, pick, force, steps=steps, flexible=flexible)
    if drift:
        # Freeze all neighbor coordinates before moving any output. Requesting
        # more alternative poses must never change the first prediction.
        keep = voters
        neighbors = xyz[keep]
        support = values[keep]
        if population is not None:
            population.update(
                ids=kept[keep],
                positions=initial,
                corrected=neighbors,
                values=support,
                policy=policy,
            )
        positions = {idx: j for j, idx in enumerate(keep)}
        for idx in ids:
            if idx in positions:
                xyz[idx] = move(case.graph, neighbors, support, positions[idx])
    return xyz, ids, scores, kept


def evaluate(base, model, graph, pool, *, basin=False):
    parameter_count(model, basin=basin)
    values = model(expanded(base, model, graph, pool))
    if basin:
        policy = rule(basin)
        modes = Basins(pool["poses_A"], values, graph=graph, limit=policy.limit)
        values = modes.free_energy(policy)
    return values
