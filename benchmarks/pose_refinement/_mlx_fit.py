"""Original MLX optimizer for the full and shape-only rigid field models."""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

EPOCHS = 20


class Motion(nn.Module):
    def __init__(self, width, channels):
        super().__init__()
        self.inner = nn.Linear(width, 48)
        self.middle = nn.Linear(48, 48)
        self.head = nn.Linear(48, channels)

    def __call__(self, s, v, q, shape):
        if shape:
            s = s * mx.array([1.] * 4 + [0.] * 28 + [1.] + [0.] * 4 + [1.])
            v = v * mx.array([1.] * 4 + [0.] * 28 + [1.] * 3)[..., None]
        axial = v[..., 32:33, :]
        norms = mx.sqrt(mx.sum(v * v, axis=-1))
        axis_projection = mx.sum(v * axial, axis=-1)
        radial_projection = mx.sum(v * q[..., None, :], axis=-1)
        radius = mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True))
        values = mx.concatenate([s, norms, axis_projection, radial_projection, radius], axis=-1)
        latent = nn.silu(self.inner(mx.clip(values, -4., 4.)))
        logits = self.head(nn.silu(self.middle(latent)))
        field = mx.sum(logits[..., None] * v, axis=-2)
        return field, logits


def cross(a, b):
    return mx.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def loss(model, s, v, q, inverse, target, weight, valid, shape):
    field, logits = model(s, v, q, shape)
    unit = valid / mx.sum(valid, axis=1, keepdims=True)
    mean = mx.sum(field * unit[..., None], axis=1)
    torque = mx.sum(cross(q, field) * unit[..., None], axis=1)
    spin = (inverse @ torque[..., None])[..., 0]
    displacement = mean[:, None, :] + cross(spin[:, None, :], q)

    def mse(d):
        return mx.sum(mx.sum(d * d, axis=-1) * unit, axis=1)

    reg = mx.sum(mx.mean(logits**2, axis=-1) * unit, axis=1)
    cost = mse(displacement - target) + .025 * mse(field - target) + .0001 * reg
    return mx.mean(cost * weight)


def batch(items, weights, channels):
    count = len(items) * 24
    n = max(row["s"].shape[1] for row in items)
    s = np.zeros((count, n, 38), dtype=np.float16)
    v = np.zeros((count, n, channels, 3), dtype=np.float16)
    q = np.zeros((count, n, 3), dtype=np.float32)
    target = np.zeros_like(q)
    valid = np.zeros((count, n), dtype=np.float32)
    inverse = np.zeros((count, 3, 3), dtype=np.float32)
    total = np.zeros(count, dtype=np.float32)
    for i, case in enumerate(items):
        p = slice(24 * i, 24 * i + 24)
        m = case["s"].shape[1]
        s[p, :m] = case["s"]
        v[p, :m] = case["v"]
        q[p, :m] = case["q"]
        target[p, :m] = case["target"]
        valid[p, :m] = 1.
        inverse[p] = case["inverse"]
        total[p] = case["weight"] * weights[case["key"]]
    return [mx.array(a).astype(mx.float32) for a in (s, v, q, inverse, target, total, valid)]


def _portable_prediction(case, layers, map_module, shape):
    scalar, vector = case["s"].copy(), case["v"].copy()
    if shape:
        scalar[..., 4:32] = 0.
        scalar[..., 33:37] = 0.
        vector[..., 4:32, :] = 0.
    inputs, vectors = map_module._numeric(scalar, vector, case["q"])
    return map_module._forward(inputs, vectors, layers)


def train(data, weights, fold, shape, modules, *, epochs=EPOCHS):
    mx.set_cache_limit(150 * 1024**2)
    channels = len(modules.native.VECTOR_NAMES)
    seed = 331 + fold
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    model = Motion(modules.models.WIDTH, channels)
    model.train()
    optimizer = optim.AdamW(learning_rate=.003, weight_decay=.01)
    grads = nn.value_and_grad(model, loss)
    trace = []
    for epoch in range(epochs):
        cases = sorted(data, key=lambda row: row["s"].shape[1] + rng.normal(0, 2.5))
        chunks = [cases[i:i + 16] for i in range(0, len(cases), 16)]
        rng.shuffle(chunks)
        if epoch == 15:
            optimizer.learning_rate = .0009
        running = 0.
        for rows in chunks:
            value, gradient = grads(model, *batch(rows, weights, channels), shape)
            gradient, _ = optim.clip_grad_norm(gradient, 2.)
            optimizer.update(model, gradient)
            mx.eval(model.parameters(), optimizer.state, value)
            running += value.item() * len(rows)
        if not np.isfinite(running):
            raise FloatingPointError("Nonfinite rigid training loss")
        trace.append(running / len(data))
    model.eval()
    arrays = {name + "_" + field: np.array(getattr(getattr(model, name), field))
              for name in modules.models.LAYERS for field in ("weight", "bias")}
    layers = tuple((arrays[f"{name}_weight"], arrays[f"{name}_bias"]) for name in modules.models.LAYERS)
    case = data[0]
    native, _ = model(*batch([case], weights, channels)[:3], shape)
    portable = _portable_prediction(case, layers, modules.map, shape)
    discrepancy = float(abs(np.array(native) - portable).max())
    if discrepancy > 1.e-4:
        raise ValueError(f"MLX to NumPy discrepancy {discrepancy}")
    mx.clear_cache()
    return arrays, trace, discrepancy
