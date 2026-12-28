"""Isobar. Control translation, rotation and torsions with separable forces.

The QR basis spans allowed infinitesimal motion in Cartesian space. A
torsion's displacement often includes translation and rotation. Projecting
out the earlier directions keeps each part from double-counting the others.
"""

import numpy as np
from docking.tributary import eddy
from docking.rapids.sluice import cap


def project(field, x):
    j, motion = field.design(x)
    q, r = np.linalg.qr(j, mode="reduced")
    return j, q, r @ motion


def axes(length):
    return np.minimum(2, np.arange(length) // 3)


def correct(field, x, weights, scale=1.0, radius=0.90):
    j, q, m = project(field, x)
    if weights.shape == (eddy.WIDTH,):
        work = m @ weights
    elif weights.shape == (3, eddy.WIDTH):
        work = np.sum(m * weights[axes(len(m))], axis=1)
    else:
        raise ValueError("Invalid motion weights")
    delta = np.linalg.lstsq(j, q @ work, rcond=1.0e-7)[0]
    # A soft RMS limit precedes the hard atom-wise and angular limits.
    delta *= scale / np.sqrt(1.0 + np.dot(work, work) / (len(x) * 0.50**2))
    return eddy.move(x, field.hinges, cap(j, delta, radius, 0.42))
