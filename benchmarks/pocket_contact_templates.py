"""Prepare directional contact triplets from registered training ligands."""

from itertools import combinations, zip_longest

import numpy as np
from scipy.spatial.distance import cdist


MAX_TEMPLATES = 64
KINDS = {"acceptor", "donor", "positive", "negative", "hydrophobic"}
ANCHOR_PRIORITY = {"Metal": 4, "Negative": 3, "Positive": 3, "Donor": 2, "Acceptor": 2}


def axis_at(graph, coordinates, atom):
    neighbors = [x.GetIdx() for x in graph.GetAtomWithIdx(atom).GetNeighbors() if x.GetAtomicNum() > 1]
    if not neighbors:
        return np.zeros(3)
    delta = coordinates[atom] - coordinates[neighbors]
    vector = np.sum(delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), .01), axis=0)
    magnitude = np.linalg.norm(vector)
    return vector / magnitude if magnitude > .15 else np.zeros(3)


def features(state, observation, pose):
    ligand = observation.ligand[1]
    features = {}
    for site, partner, role, i, position in state.contacts.anchor_points(pose, observation.roles):
        if role not in KINDS:
            continue
        strength = ANCHOR_PRIORITY[partner]
        if i in features and features[i]["priority"] >= strength:
            continue
        features[i] = dict(kind=role, atom=i, position=position, direction=axis_at(ligand, pose, i),
                           partner=site, priority=strength)
    hydrophobic = [a.GetIdx() for a in ligand.GetAtoms()
                   if a.GetAtomicNum() == 6 and all(v.GetAtomicNum() in (1, 6) for v in a.GetNeighbors())]
    protein_carbon = [i for i, atom in enumerate(state.contacts.atom_names)
                      if atom.startswith("C") and state.contacts.radii[i] > 0.]
    if hydrophobic and protein_carbon:
        gap = cdist(pose[hydrophobic], state.contacts.xyz[protein_carbon])
        counts = np.sum((gap >= 2.8) & (gap <= 4.4), axis=1)
        pool = sorted(zip(counts, hydrophobic, strict=True), key=lambda x: (-x[0], x[1]))
        for mass, atom in pool[:8]:
            if mass and atom not in features:
                features[atom] = dict(kind="hydrophobic", atom=atom, position=pose[atom], direction=np.zeros(3),
                                      partner=None, priority=0)
    return sorted(features.values(), key=lambda f: (-f["priority"], f["kind"], f["atom"]))


def learn_contact_triplets(state, observations):
    """Keep co-occurring ligand features from training crystal poses in one receptor state."""
    by_ligand = []
    for ligand, observation in sorted(observations.items()):
        if observation.split != "train":
            continue
        options = []
        for alt, pose in enumerate(observation.anchors):
            if state.contacts.severe_clashes(pose, observation.roles) > 1:
                continue
            points = features(state, observation, pose)
            for triplet in combinations(points, 3):
                n = sum(f["priority"] > 0 for f in triplet)
                if n < 2:
                    continue
                a, b, c = (f["position"] for f in triplet)
                ab, ac, bc = np.linalg.norm(a - b), np.linalg.norm(a - c), np.linalg.norm(b - c)
                if min(ab, ac, bc) < 1.6:
                    continue
                area = np.linalg.norm(np.cross(b - a, c - a)) / max(ab, ac, bc) ** 2
                if area < .16:
                    continue
                quality = sum(f["priority"] for f in triplet), n, float(area), float(min(ab, ac, bc))
                options.append((quality, alt, triplet))
        options.sort(key=lambda row: row[0], reverse=True)
        kept = []
        for _, alt, triplet in options:
            if any(all(point["kind"] == prior["kind"]
                       and np.linalg.norm(point["position"] - prior["anchor_position"]) <= .8
                       for point, prior in zip(triplet, row["features"], strict=True)) for row in kept):
                continue
            fitted = []
            for point in triplet:
                direction = point["direction"] @ state.frame.rotation.T
                fitted.append({**point, "position": state.frame.from_anchor(point["position"]).tolist(),
                               "direction": direction.tolist(), "anchor_position": point["position"].tolist()})
            kept.append(dict(ligand=ligand, alternate=alt, features=fitted))
            if len(kept) == 8:
                break
        if kept:
            by_ligand.append(kept)
    return [candidate for row in zip_longest(*by_ligand) for candidate in row
            if candidate is not None][:MAX_TEMPLATES]


def write_contact_triplets(path, templates, directional=True):
    records = ["FDTRIPLET1"]
    for t in templates:
        fields = []
        for feature in t["features"]:
            vector = feature["direction"] if directional else [0., 0., 0.]
            fields.extend([feature["kind"], *(f"{x:.8f}" for x in (*feature["position"], *vector))])
        records.append(" ".join(fields))
    with path.open("x") as stream:
        stream.write("\n".join(records) + "\n")
