"""Build independently scored candidate pools from one or more query geometries."""

import numpy as np
from docking.tributary import observables
from docking.rapids import cairn, sounding
from . import origami, sites, skin

SHORT = dict(seed=17, breadth=128, rounds=4, limit=96, spacing=0.58)
LONG = dict(seed=71, breadth=256, rounds=8, limit=192, spacing=0.45)
THIRD = {**SHORT, "seed": 239}
CONFIG = {
    "first": ("input", SHORT),
    "reach": ("input", LONG),
    "folio": ("folio", THIRD),
    "polish": ("polish", THIRD),
    "spare": ("spare", THIRD),
}


def candidates(system, shapes, config):
    out = {}
    x = []
    for branch, (form, params) in config.items():
        alternative = origami.with_positions(system, shapes[form])
        pocket = alternative.native()
        raw = pocket.search(**params)
        if (
            raw["attempts"] != params["breadth"] * (params["rounds"] + 2)
            or len(raw["xyz"]) == 0
        ):
            raise ValueError("Unexpected number of search starts")
        out[branch] = raw
        x.append(cairn.reduce_pairs(observables.measure(pocket, raw)[0]))
    xyz = np.concatenate([v["xyz"] for v in out.values()])
    polar, properties = sites.measure(system, xyz)
    surface, areas = skin.measure(system, xyz)
    names = sounding.names() + polar + surface
    terms = np.column_stack((np.concatenate(x), properties, areas))
    if not np.isfinite(terms).all() or terms.shape != (len(xyz), len(names)):
        raise ValueError("Incomplete contact features")
    return xyz, terms, names, out
