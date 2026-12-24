"""Tiller evaluates Trim's frozen graph and attention layers on CPU.

Only numerical arrays from the four indexed release files are read. The
checkpoint's Python objects and training state are never deserialized.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import ndtr, softmax


@lru_cache(maxsize=1)
def index():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


@lru_cache(maxsize=4)
def load(path):
    path = Path(path)
    entry = index().get(path.name)
    data = path.read_bytes()
    if entry is None or sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Expected the packaged checkpoint for {path.name}")
    weights = {}
    with ZipFile(BytesIO(data)) as archive:
        for name, (key, *shape) in entry["arrays"].items():
            weights[name] = np.frombuffer(archive.read(key), dtype="<f4").reshape(shape)
    return Network(weights, entry["config"])


def gelu(x):
    return x * ndtr(x)


class Network:
    """Inference on one molecule, without training-time batch padding or masks."""

    def __init__(self, weights, config):
        self.w = weights
        self.config = config

    def features(self, x, name):
        x = np.asarray(x, dtype=np.float32)
        return np.clip((x - self.w[name + "_mean"]) / self.w[name + "_scale"], -8, 8)

    def linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def norm(self, x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        scale = np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
        return (centered / scale) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def message(self, atoms, adjacency):
        """Ballast centers each atom on its mean environment across poses."""
        relative = atoms - atoms.mean(axis=0, keepdims=True)
        update = np.concatenate((atoms, relative, adjacency @ atoms), axis=-1)
        update = self.linear(gelu(self.linear(update, "message.0")), "message.2")
        return self.norm(atoms + update, "norm")

    def prototypes(self, atoms, adjacency):
        """Rigging learns a separate representative environment in each head."""
        poses, count, width = atoms.shape
        heads = self.config["heads"]
        for i in range(2):
            base = f"blocks.{i}."
            weights = softmax(self.linear(atoms, base + "logits"), axis=0)[..., None]
            groups = atoms.reshape(poses, count, heads, width // heads)
            prototype = (weights * groups).sum(0).reshape(count, width)
            relative = atoms - self.linear(prototype, base + "prototype")
            message = np.concatenate((atoms, relative, adjacency @ atoms), axis=-1)
            update = gelu(self.linear(message, base + "message"))
            atoms = self.norm(atoms + update, base + "norm")
        return atoms

    def transformer(self, x, prefix):
        """One pre-normalized attention block over the shortlisted poses."""
        n, width = x.shape
        heads = 4
        head = width // heads
        a = self.norm(x, prefix + ".norm1")
        attention = prefix + ".self_attn."
        qkv = a @ self.w[attention + "in_proj_weight"].T + self.w[attention + "in_proj_bias"]
        q, k, v = qkv.reshape(n, 3, heads, head).transpose(1, 2, 0, 3)
        weights = softmax((q @ k.swapaxes(1, 2)) * np.float32(head ** -.5), axis=-1)
        mixed = (weights @ v).transpose(1, 0, 2).reshape(n, width)
        x = x + self.linear(mixed, attention + "out_proj")
        ff = gelu(self.linear(self.norm(x, prefix + ".norm2"), prefix + ".linear1"))
        return x + self.linear(ff, prefix + ".linear2")

    def predict(self, atom, adjacency, context, prefix, mode):
        tokens = self.features(atom, "atom")
        tokens = gelu(self.norm(self.linear(tokens, "embedding.0"), "embedding.1"))
        if prefix:
            tokens = self.message(tokens, adjacency)
        else:
            tokens = self.prototypes(tokens, adjacency)
        weights = softmax(self.linear(tokens, "attention"), axis=1)
        poses = np.column_stack((tokens.mean(1), tokens.max(1), (tokens * weights).sum(1), context))
        poses = gelu(self.norm(self.linear(poses, prefix + "input.0"), prefix + "input.1"))
        poses = self.transformer(poses, prefix + "context" if prefix else "pose_context")
        latent = gelu(self.linear(self.norm(poses, prefix + "output.0"), prefix + "output.1"))
        outputs = self.linear(latent, prefix + "output.3")
        scores = outputs[:, 0] + .4 * outputs[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite pose confidence")
        policy = self.config.get("by_pose_count", {}).get(mode, {}).get(str(len(scores)), {})
        return (scores, policy.get("penalty", self.config["penalties"][mode]),
                policy.get("threshold", self.config["thresholds"][mode]))


def ballast_scores(path, atom, edges, features, *, site):
    from .context import adjacency

    net = load(str(Path(path).resolve()))
    mode = "shortlist" if site else "short_box"
    return net.predict(atom, adjacency(edges, atom.shape[1]), net.features(features, mode),
                       "site." if site else "box.", mode)


def rigging_scores(path, atom, edges, box, marker=None):
    from .context import adjacency, common_features

    net = load(str(Path(path).resolve()))
    site = marker is not None
    atom, raw, geometry = common_features(atom, box, marker)
    flags = np.tile(np.array([float(site), 1.], np.float32), (len(atom), 1))
    context = np.column_stack((net.features(raw, "box"), net.features(geometry, "marker") * site, flags))
    return net.predict(atom, adjacency(edges, atom.shape[1]), context, "", "site" if site else "box")
