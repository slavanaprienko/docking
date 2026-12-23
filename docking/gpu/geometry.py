"""Differentiable version of src/refinement/physics/basis.cpp for one pocket."""

import torch


def _dot(a, b):
    return (a * b).sum(-1)


def _support(atom, direction):
    axis = atom[..., 3:6]
    length2 = _dot(axis, axis)
    inv = (length2 + 0.01).reciprocal()
    aligned = 0.5 * (1 + _dot(axis, direction) * inv.sqrt())
    return 1 + length2 * inv * (aligned.square() - 1)


def _group(values, dim, ids, count):
    shape = list(values.shape)
    shape[dim] = count
    return values.new_zeros(shape).index_add(dim, ids, values)


def _cross(a, b):
    # All pairs except those that belong to a single receptor residue.
    return _dot(a.sum(-2), b.sum(-2)) - _dot(a, b).sum(-1)


def _features(protein, ligand, pt, lt, residues, n_residues):
    p, lig = protein[None, None], ligand[:, :, None]
    delta = p[..., :3] - lig[..., :3]
    dd = _dot(delta, delta)
    dist = (dd + 1e-6).sqrt()
    u = delta / dist[..., None]
    t = (7 - dd.clamp_min(36).sqrt()).clamp(0, 1)
    cut = t.pow(3) * (10 + t * (-15 + 6 * t))
    gap = dist - p[..., 6] - lig[..., 6]

    def bell(x):
        return cut * (-x.square()).exp()

    v = gap + 0.24
    overlap = 0.25 * ((v.square() + 0.01).sqrt() - v).square()
    contact = bell((gap - 0.40) / 0.45)
    radial = torch.stack(
        (
            cut * overlap,
            bell((gap + 0.75) / 0.35),
            bell((gap + 0.20) / 0.36),
            contact,
            bell((gap - 1.10) / 0.60),
            bell((gap - 2) / 0.85),
        ),
        -1,
    )
    radial = _group(radial, 2, pt, 10)
    ph, pd, pa = (p[..., i] != 0 for i in (7, 8, 9))
    ld, la = (lig[..., i] != 0 for i in (8, 9))
    iso = bell((dist - 2.92) / 0.55)
    aligned = iso * _support(p, -u) * _support(lig, u)
    donor, acceptor = ld & pa, la & pd
    ionic = (-p[..., 10] * lig[..., 10]).clamp_min(0) * bell((dist - 3.08) / 1.35)
    polar = aligned * (donor | acceptor) + ionic
    hydro = contact * ph
    depth = gap - 0.8
    burial = 0.5 * cut * (1 - depth / (depth.square() + 0.16).sqrt())
    density = burial.sum(-1)
    buried = density / (1 + density)
    da = torch.stack((aligned * donor, aligned * acceptor), -1)
    batched = _group(da, 2, residues, n_residues)
    ds, ac = da.sum(-2).unbind(-1)
    competition = (
        0.5
        * (da.sum(-2).square() - batched.square().sum(-2))
        / (1 + da.sum(-2).square())
    )
    hbond = torch.stack(
        (
            (iso * donor).sum(-1),
            (iso * acceptor).sum(-1),
            ds,
            ac,
            (aligned * (ld & pd & ~pa)).sum(-1),
            (aligned * (la & pa & ~pd)).sum(-1),
            ds / (1 + ds),
            ac / (1 + ac),
            *competition.unbind(-1),
        ),
        -1,
    )
    burial_terms = torch.stack(
        (
            density,
            (burial * (pd | pa | (p[..., 10] != 0))).sum(-1),
            (burial * ph).sum(-1),
            buried * ld.squeeze(-1) / (1 + ds),
            buried * la.squeeze(-1) / (1 + ac),
            buried * (ligand[..., 10] != 0) / (1 + ionic.sum(-1)),
        ),
        -1,
    )

    def moments(w):
        vector = w[..., None] * u
        mass = w.sum(-1)
        dipole = vector.sum(-2).square().sum(-1)
        groups = _group(torch.cat((w[..., None], vector), -1), 2, residues, n_residues)
        scalar, vec = groups[..., :1], groups[..., 1:]
        return (
            mass,
            1 + mass.square(),
            dipole,
            0.5 * _cross(scalar, scalar),
            0.5 * _cross(vec, vec),
            scalar,
            vec,
        )

    mass, norm, dip, cross_mass, cross_dot, _, _ = moments(contact)
    pm, pn, dp, cp, vp, sp, up = moments(polar)
    hm, hn, dh, ch, vh, sh, uh = moments(hydro)
    second = (contact[..., None, None] * u.unsqueeze(-1) * u.unsqueeze(-2)).flatten(-2)
    tensors = _group(second, 2, residues, n_residues)
    tensor_cross = 0.5 * _cross(tensors, tensors)
    total = second.sum(-2)
    trace = total[..., ::4].sum(-1)
    anisotropy = _dot(total, total) - trace.square() / 3
    pt_trace = (polar * _dot(u, u)).sum(-1)
    mix = 1 + (pm + hm).square()
    cm, vm = _cross(sp, sh), _cross(up, uh)
    angular = torch.stack(
        (
            dip / norm,
            anisotropy / norm,
            (mass * trace - dip) / norm,
            cross_mass / norm,
            0.25 * (cross_mass - 2 * cross_dot + tensor_cross) / norm,
            0.25 * (cross_mass + 2 * cross_dot + tensor_cross) / norm,
            dp / pn,
            (pm * pt_trace - dp) / pn,
            0.5 * (cp - vp) / pn,
            dh / hn,
            0.5 * (ch - vh) / hn,
            0.5 * (cm - vm) / mix,
            0.5 * (cm + vm) / mix,
        ),
        -1,
    )
    return torch.cat(
        [
            _group(x, 1, lt, 10).flatten(1)
            for x in (radial, hbond, burial_terms, angular)
        ],
        1,
    )


class Pocket:
    """Cache the receptor and categorical labels across batches of ligand poses."""

    def __init__(self, encoded, *, device="cuda", dtype=torch.float32):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float32 or float64 for geometry")
        self.protein = torch.tensor(encoded.protein, dtype=dtype, device=device)
        self.pt = torch.tensor(encoded.p_types, dtype=torch.long, device=device)
        self.lt = torch.tensor(encoded.l_types, dtype=torch.long, device=device)
        ids = torch.tensor(encoded.residues, dtype=torch.long)
        labels, idx = torch.unique(ids, return_inverse=True)
        self.residues = idx.to(device)
        self.n_residues = len(labels)

    def features(self, ligand, *, batch_size=8):
        """Ligand input is (poses, atoms, 11) in the public physics encoding."""
        if ligand.ndim != 3 or ligand.shape[1:] != (len(self.lt), 11) or batch_size < 1:
            raise ValueError("Invalid ligand layout or batch size")
        if ligand.device != self.protein.device or ligand.dtype != self.protein.dtype:
            raise ValueError("Ligand and pocket device and dtype must match")
        if not len(ligand) or not len(self.lt) or not len(self.pt):
            return ligand.sum((1, 2))[:, None].expand(-1, 890) * 0
        return torch.cat(
            [
                _features(
                    self.protein, part, self.pt, self.lt, self.residues, self.n_residues
                )
                for part in ligand.split(batch_size)
            ]
        )
