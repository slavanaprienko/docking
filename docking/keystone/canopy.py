"""Canopy. Search three query-only starting shapes with independent long searches."""

from . import studio

CONFIG = {
    "polished-long": ("polish", {**studio.LONG, "seed": 193}),
    "alternate-long": ("folio", {**studio.LONG, "seed": 71}),
    "extra-long": ("spare", {**studio.LONG, "seed": 1123}),
}


def candidates(system, shapes):
    return studio.candidates(system, shapes, CONFIG)
