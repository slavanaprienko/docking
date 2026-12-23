"""Finite rigid-body updates for batches of ligand coordinates in Å."""

import numpy as np


RIDGE = 0.05


def _finite(value, name):
    value = np.asarray(value)
    if np.iscomplexobj(value):
        raise ValueError(f"Expected finite real {name}")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"Expected finite real {name}")
    return value


def _poses(x):
    coords = _finite(x, "coordinates")
    if coords.ndim != 3 or coords.shape[1] == 0 or coords.shape[2] != 3:
        raise ValueError("Expected coordinates with shape (poses, atoms >= 1, 3)")
    return coords


def _scalar(value, name, nonnegative=False):
    number = _finite(value, name)
    if number.ndim != 0 or (nonnegative and number < 0):
        raise ValueError(f"Invalid scalar {name}")
    return float(number)


def _rms(displacement):
    magnitude = np.max(np.abs(displacement), axis=(1, 2))
    normalized = displacement / np.where(magnitude > 0., magnitude, 1.)[:, None, None]
    return magnitude * np.sqrt(np.einsum("pni,pni->p", normalized, normalized) / displacement.shape[1])


def _norm(vectors):
    return np.hypot(np.hypot(vectors[:, 0], vectors[:, 1]), vectors[:, 2])


def _centered(x):
    center = x.mean(axis=1)
    centered = _finite(x - center[:, None, :], "centered coordinates")
    scale = _finite(np.maximum(1., _rms(centered)), "RMS radii")
    return center, centered, scale


def basis(x):
    """Return q, scale, inverse and center for (poses, atoms, 3) coordinates.

    Center each pose and divide by its RMS radius, with a 1 Å scale floor.
    Invert the mean rotational design matrix (q·q)I − q qᵀ plus 0.05 I.
    """
    center, centered, scale = _centered(_poses(x))
    q = centered / scale[:, None, None]
    outer = np.einsum("pni,pnj->pij", q, q) / q.shape[1]
    trace = np.trace(outer, axis1=1, axis2=2)
    inverse = np.linalg.inv((trace[:, None, None] + RIDGE) * np.eye(3) - outer)
    return {"q": q, "scale": scale, "inverse": inverse, "center": center}


def project(x, force):
    """Project per-atom displacement vectors in Å onto twists of shape (poses, 6).

    The first three columns are mean translation. The last three describe
    scaled rotation with linearized displacement w × q in Å.
    """
    data = basis(x)
    q = data["q"]
    field = _finite(force, "per-atom displacements")
    if field.shape != q.shape:
        raise ValueError("Displacements must have the same shape as coordinates")
    torque = np.cross(q, field).mean(axis=1)
    w = np.einsum("pij,pj->pi", data["inverse"], torque)
    return _finite(np.concatenate((field.mean(axis=1), w), axis=1), "projected twists")


def _limit(norm, maximum):
    coefficient = np.ones_like(norm)
    np.divide(maximum, norm, out=coefficient, where=norm > maximum)
    return coefficient[:, None]


def _rigid(x, centered, scale, t, w):
    length = _norm(w)
    direction = np.zeros_like(w)
    np.divide(w, length[:, None], out=direction, where=length[:, None] > 0.)
    angle = (length / scale)[:, None, None]
    axes = direction[:, None, :]
    perpendicular = np.cross(axes, centered)
    shift = (np.sin(angle) * perpendicular
             + (2 * np.sin(angle / 2)**2) * np.cross(axes, perpendicular))
    return _finite(x + (shift + t[:, None, :]), "moved coordinates")


def move(x, twist, max_rms=0.85, max_angle_deg=18., factor=1.):
    """Apply scaled twists as proper rotations about each pose center and translations.

    Apply factor, clamp the rotation angle, then reduce translation and
    rotation together to bound the linearized RMS displacement. The finite
    rotation follows the shorter chord displacement and obeys the RMS bound.
    """
    x = _poses(x)
    twist = _finite(twist, "twists")
    if twist.shape != (len(x), 6):
        raise ValueError("Expected twists with shape (poses, 6)")
    bound = _scalar(max_rms, "max_rms", nonnegative=True)
    max_angle = np.deg2rad(_scalar(max_angle_deg, "max_angle_deg", nonnegative=True))
    multiplier = _scalar(factor, "factor")
    _, centered, scale = _centered(x)
    q = centered / scale[:, None, None]

    t, w = np.split(_finite(multiplier * twist, "scaled twists"), 2, axis=1)
    w = w * _limit(_finite(_norm(w) / scale, "rotation angles"), max_angle)
    linear = _finite(t[:, None, :] + np.cross(w[:, None, :], q), "linearized displacements")
    coefficient = _limit(_finite(_rms(linear), "linearized RMS displacements"), bound)
    t, w = t * coefficient, w * coefficient
    result = _rigid(x, centered, scale, t, w)

    # At the boundary, rounding in absolute coordinates can lengthen a shift.
    # Retry only those poses with a margin for coordinate precision.
    actual = _rms(result - x)
    over = actual > bound
    if np.any(over):
        magnitude = np.max(np.maximum(np.abs(x[over]), np.abs(result[over])), axis=(1, 2))
        margin = 8 * np.finfo(float).eps * np.maximum(1., magnitude)
        retry = (np.maximum(0., bound - margin) / actual[over])[:, None]
        reduced = _rigid(x[over], centered[over], scale[over], t[over] * retry, w[over] * retry)
        result[over] = np.where((_rms(reduced - x[over]) <= bound)[:, None, None], reduced, x[over])
    return result
