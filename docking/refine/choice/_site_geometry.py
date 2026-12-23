"""Rigid-frame-invariant geometric primitives for atom environments."""

import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-8)


def ramp(v, lo, hi):
    return np.clip((v - lo) / (hi - lo), 0., 1.)


def bell(value, center, width):
    return np.exp(-.5 * ((value - center) / width) ** 2)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def sum_at(values, index, n):
    return np.bincount(index, weights=values, minlength=n)


def max_at(values, index, n):
    out = np.zeros(n, np.float32)
    np.maximum.at(out, index, values)
    return out


def min_at(values, index, n, cap):
    out = np.full(n, cap, np.float32)
    np.minimum.at(out, index, values)
    return out


def bond_axes(xyz, edges):
    u, v = edges.T
    result = np.zeros_like(xyz)
    vectors = unit(xyz[..., u, :] - xyz[..., v, :])
    np.add.at(result.swapaxes(0, 1), u, vectors.swapaxes(0, 1))
    np.add.at(result.swapaxes(0, 1), v, -vectors.swapaxes(0, 1))
    degree = np.bincount(edges.ravel(), minlength=xyz.shape[1])
    confidence = np.linalg.norm(result, axis=-1) / np.maximum(degree, 1)
    return unit(result), degree, confidence


def ring_geometry(xyz, rings):
    center = np.empty((len(xyz), len(rings), 3))
    normal = np.empty_like(center)
    by_atom = np.zeros_like(xyz)
    for i, ring in enumerate(rings):
        local = xyz[:, ring]
        center[:, i] = local.mean(axis=1)
        shifted = local - center[:, i, None]
        normal[:, i] = unit(np.cross(shifted, np.roll(shifted, -1, axis=1)).sum(axis=1))
        by_atom[:, ring] = normal[:, i, None]
    return center, normal, by_atom


def oriented_factors(direction, axis, degree, lone_pair, normal, hydrogen):
    """Separate donor and acceptor angular factors on donor-to-partner directions."""
    exterior = dot(direction, axis)
    known = np.linalg.norm(axis, axis=-1) > .25
    h_valid = (np.square(hydrogen).sum(axis=-1) > .25).any(axis=-1)
    h_cos = np.einsum("ei,ehi->eh", direction, hydrogen).max(axis=-1)
    approximate_donor = ramp(exterior, -.25, np.where(degree == 1, .32, .75))
    donor = np.where(h_valid, ramp(h_cos, .35, .92), np.where(known, approximate_donor, .40))

    generic = ramp(exterior, -.28, .68)
    terminal = bell(exterior, .58, .41) * ramp(exterior, -.28, .13)
    planar_ring = ramp(exterior, -.05, .73) * (1. - .75 * ramp(abs(dot(direction, normal)), .22, .80))
    model_acceptor = np.where(lone_pair == 2, planar_ring, np.where(lone_pair == 1, terminal, generic))
    acceptor = np.where(known, model_acceptor, .40)
    return donor, acceptor


def hbond_range(distance):
    return ramp(distance, 2.1, 2.66) * ramp(distance, 4.05, 3.05)


def enclosure(direction, weight, index, n):
    mass = sum_at(weight, index, n)
    vector = np.column_stack([sum_at(weight * row, index, n) for row in direction.T])
    anisotropy = np.linalg.norm(vector, axis=1) / np.maximum(mass, 1.e-8)
    buried = ramp(mass, 2.3, 8.0) * ramp(1. - anisotropy, .14, .69)
    return mass, anisotropy, buried
