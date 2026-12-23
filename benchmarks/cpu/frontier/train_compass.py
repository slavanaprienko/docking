"""Learn a pocket- and ligand-conditioned mixture of Tessera interaction fields."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import gemmi
import numpy as np
from scipy import sparse

from docking.refine import compass, tessera
from benchmarks.cpu.frontier.train_tessera import DATA, ROOT, WIDTH, group_softmax


CONTEXT = ROOT / "compass-context"
EXPERTS = 4


def prepare_query(query):
    try:
        ligand = ROOT / "quay-ligands" / f"{query}.cif"
        return query, compass.ligand_context(str(ligand.resolve()))
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        print("query context failed", query, str(error)[:300], flush=True)
        return query, None


def prepare_donor(request):
    donor, corpus = request
    try:
        with np.load(corpus / donor / "coordinates.npz") as data:
            points = data["references_A"][int(data["primary_reference"])]
            elements = np.array([gemmi.Element(element).atomic_number for element in data["ccd_elements"]])
        low, high = points.min(0), points.max(0)
        center, size = (low + high) / 2, np.maximum(20., high - low + 8.)
        receptor = corpus / donor / "receptor.cif"
        pocket = compass.pocket_context(str(receptor.resolve()), tuple(map(float, center)), tuple(map(float, size)))
        return donor, (pocket, points, elements)
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        print("pocket context failed", donor, str(error)[:300], flush=True)
        return donor, None


def generate(paths, corpus, workers):
    CONTEXT.mkdir(exist_ok=True)
    pending = []
    queries, donors = set(), set()
    for path in paths:
        dest = CONTEXT / path.name
        if dest.exists():
            continue
        with np.load(path) as data:
            pairs = data["pairs"].tolist()
        pending.append((dest, pairs))
        for pair in pairs:
            query, donor = pair.split("__")
            queries.add(query)
            donors.add(donor)
    if not pending:
        return
    print("precompute", len(queries), "distinct query chemistries and", len(donors), "distinct pockets", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        query_features = {}
        for i, (query, value) in enumerate(pool.map(prepare_query, sorted(queries), chunksize=8), 1):
            query_features[query] = value
            if i % 1000 == 0:
                print("query contexts", i, "of", len(queries), flush=True)
        donor_features = {}
        for i, (donor, value) in enumerate(pool.map(prepare_donor, [(donor, corpus) for donor in sorted(donors)], chunksize=4), 1):
            donor_features[donor] = value
            if i % 500 == 0:
                print("pocket contexts", i, "of", len(donors), flush=True)
    for i, (dest, pairs) in enumerate(pending, 1):
        rows = []
        for pair in pairs:
            query, donor = pair.split("__")
            ligand, receptor = query_features[query], donor_features[donor]
            if ligand is None or receptor is None:
                rows.append(None)
                continue
            chemistry, n = ligand
            pocket, points, elements = receptor
            rows.append((np.r_[chemistry, pocket, compass.marker_context(points, elements, n)],
                         np.r_[chemistry, pocket, compass.marker_context(None, None, n)]))
        good = next(row for row in rows if row is not None)
        mask = np.array([row is not None for row in rows])
        site = np.stack([row[0] if row is not None else np.zeros_like(good[0]) for row in rows])
        box = np.stack([row[1] if row is not None else np.zeros_like(good[1]) for row in rows])
        partial = dest.with_suffix(".tmp.npz")
        np.savez_compressed(partial, pairs=pairs, site=site, box=box, valid=mask)
        partial.replace(dest)
        if i % 5 == 0:
            print("context shards", i, "of", len(pending), flush=True)


def load_batch(path, validation):
    with np.load(path) as data, np.load(CONTEXT / path.name) as features:
        if not np.array_equal(data["pairs"], features["pairs"]):
            raise ValueError("Compass contexts and pair fields do not match")
        counts = data["counts"]
        selected = (data["validation"] == validation) & features["valid"]
        if not np.any(selected):
            return None
        keep = np.repeat(selected, counts)
        matrix = sparse.csr_matrix((data["data"], data["indices"], data["indptr"]), shape=(len(keep), WIDTH))[keep]
        return (matrix, data["energy"][keep], data["rmsd"][keep], counts[selected], data["heavy"][selected],
                data["family"][selected], features["site"][selected], features["box"][selected])


def derivative(batch, experts, coefficients, prior, mean, scale, family_weights, rng):
    matrix, energy, rmsd, counts, heavy, families, site, box = batch
    context = np.where((rng.random(len(site)) < .25)[:, None], box, site)
    design, mixture = compass.gate(context, mean, scale, coefficients)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    scale_energy = np.repeat(1.5 * np.sqrt(heavy / 25.), counts)
    near = rmsd <= 2.
    valid = np.add.reduceat(near.astype(np.int32), offsets) > 0
    fields = matrix @ experts
    repeated = np.repeat(mixture, counts, axis=0)
    score = -(energy + (fields * repeated).sum(1)) / scale_energy
    prediction = group_softmax(score, offsets, counts)
    target = group_softmax(-rmsd / .85 + near, offsets, counts)
    conditional = group_softmax(np.where(near, score, -1.e6), offsets, counts) * near
    weight = np.array([family_weights[family] for family in families]) * np.where(valid, 1., .2)
    weight = np.repeat(weight / max(weight.sum(), 1.e-8), counts)
    deriv = (target - prediction + .7 * (conditional - prediction) * np.repeat(valid, counts)) * weight / scale_energy
    expert_grad = matrix.T @ (deriv[:, None] * repeated) + .02 * (experts - prior[:, None])
    # Pull neighboring radial knots together while allowing distinct chemical fields.
    curve_diff = np.diff(experts.reshape(-1, 13, EXPERTS), axis=1)
    smooth = np.zeros_like(experts).reshape(-1, 13, EXPERTS)
    smooth[:, :-1] -= curve_diff
    smooth[:, 1:] += curve_diff
    expert_grad += .03 * smooth.reshape(WIDTH, EXPERTS)
    gate_grad = np.add.reduceat(deriv[:, None] * fields, offsets, axis=0)
    gate_grad = mixture * (gate_grad - (gate_grad * mixture).sum(1, keepdims=True))
    gate_grad = design.T @ gate_grad + .002 * coefficients
    loss = -np.sum(weight * target * np.log(np.maximum(prediction, 1.e-20)))
    return expert_grad, gate_grad, float(loss)


def adam(value, gradient, velocity, second, step, rate):
    velocity *= .9
    velocity += .1 * gradient
    second *= .999
    second += .001 * np.square(gradient)
    value -= rate * (velocity / (1. - .9 ** step)) / (np.sqrt(second / (1. - .999 ** step)) + 1.e-8)


def check(paths, experts, coefficients, mean, scale, prior):
    strengths = (.5, .75, 1., 1.25, 1.5)
    hits = {name: Counter() for name in ("site", "box")}
    native = fixed = cases = oracle = 0
    for path in paths:
        batch = load_batch(path, True)
        if batch is None:
            continue
        matrix, energy, rmsd, counts, _, _, site, box = batch
        fields = matrix @ experts
        offset = np.r_[0, np.cumsum(counts)]
        fixed_energy = energy + matrix @ prior
        scores = {}
        for name, context in (("site", site), ("box", box)):
            _, weights = compass.gate(context, mean, scale, coefficients)
            scores[name] = (fields * np.repeat(weights, counts, axis=0)).sum(1)
        for start, end in zip(offset[:-1], offset[1:], strict=True):
            cases += 1
            oracle += int(rmsd[start:end].min() <= 2.)
            native += int(rmsd[start + np.argmin(energy[start:end])] <= 2.)
            fixed += int(rmsd[start + np.argmin(fixed_energy[start:end])] <= 2.)
            for name, correction in scores.items():
                for strength in strengths:
                    index = start + np.argmin(energy[start:end] + strength * correction[start:end])
                    hits[name][strength] += int(rmsd[index] <= 2.)
    strength = max(strengths, key=lambda k: (hits["site"][k] + hits["box"][k], -k))
    return dict(cases=cases, oracle=oracle, native=native, fixed=fixed, site=dict(hits["site"]), box=dict(hits["box"]),
                strength=strength, site_hits=hits["site"][strength], box_hits=hits["box"][strength])


def train(paths, args):
    contexts = []
    count = Counter()
    for path in paths:
        with np.load(path) as data, np.load(CONTEXT / path.name) as features:
            mask = ~data["validation"] & features["valid"]
            contexts.extend((features["site"][mask], features["box"][mask]))
            count.update(data["family"][mask].tolist())
    values = np.concatenate(contexts)
    mean, scale = values.mean(0), np.maximum(values.std(0), .02)
    family_weights = {family: 1. / np.sqrt(n) for family, n in count.items()}
    info = json.loads(args.field.with_suffix(".json").read_text())
    prior = tessera.load(str(args.field.resolve())) * info["strength"]
    rng = np.random.default_rng(17)
    experts = np.repeat(prior[:, None], EXPERTS, axis=1)
    experts += rng.normal(0, .008, experts.shape).astype(np.float32) * (np.abs(experts) > 1.e-6)
    coefficients = rng.normal(0, .035, (len(mean) + 1, EXPERTS)).astype(np.float32)
    first, second = np.zeros_like(experts), np.zeros_like(experts)
    gate_first, gate_second = np.zeros_like(coefficients), np.zeros_like(coefficients)
    best = -1
    steps = 0
    for epoch in range(1, args.epochs + 1):
        losses = []
        for i in rng.permutation(len(paths)):
            batch = load_batch(paths[i], False)
            if batch is None:
                continue
            expert_grad, gate_grad, loss = derivative(batch, experts, coefficients, prior, mean, scale, family_weights, rng)
            steps += 1
            adam(experts, expert_grad, first, second, steps, .0025)
            adam(coefficients, gate_grad, gate_first, gate_second, steps, .012)
            np.clip(experts, -.9, .9, out=experts)
            experts.reshape(-1, 13, EXPERTS)[:, 0, :] = 0.
            losses.append(loss)
        report = check(paths, experts, coefficients, mean, scale, prior)
        print("epoch", epoch, "loss", round(float(np.mean(losses)), 5), report, flush=True)
        performance = report["site_hits"] + report["box_hits"]
        if performance > best:
            best = performance
            temporary = ROOT / "compass.tmp.npz"
            np.savez_compressed(temporary, experts=experts, gate=coefficients, mean=mean, scale=scale,
                                strength=report["strength"])
            temporary.replace(ROOT / "compass.npz")
            report.update(epoch=epoch, training_cases=sum(count.values()), training_families=len(count), experts=EXPERTS)
            (ROOT / "compass.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(DATA.glob("block-*.npz"))
    if not paths:
        raise ValueError("No Tessera training data")
    generate(paths, args.corpus, args.workers)
    train(paths, args)
