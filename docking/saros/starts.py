"""Control the starting conformer and seed independently for each search."""

import numpy as np
from docking.keystone import folio, origami, truss


SEEDS = (1009, 2017, 3541, 4877, 6091, 7411)
REPEAT = {
    role: (form, {**config, "seed": seed})
    for (role, (form, config)), seed in zip(truss.CONFIG.items(), SEEDS, strict=True)
}
EXTRA = {role: (role, params) for role, (_, params) in REPEAT.items()}


def choose(s, baseline, pool):
    """Farthest-first other shapes, with priority for rigid fragment novelty."""
    if not pool:
        return {role: baseline[form] for role, (form, _) in REPEAT.items()}, 0
    floor = min(row[0] for row in pool)
    active = [(e, xyz - xyz.mean(0)) for e, _, xyz in pool if e <= floor + 5]
    locked = origami.locked(s)
    distances = [origami.fixed_distances(x, locked) for _, x in active]
    options = set(range(len(active)))
    low = np.full(len(active), np.inf)
    rms = np.full(len(active), np.inf)

    def register(p):
        rigid = origami.fixed_distances(p, locked)
        for i in options:
            d = (
                float(np.sqrt(np.mean((rigid - distances[i]) ** 2)))
                if len(rigid)
                else 0.0
            )
            low[i] = min(low[i], d)
            rms[i] = min(rms[i], folio.deviation(p, active[i][1], s.symmetry))

    for xyz in baseline.values():
        register(xyz)
    chosen = []
    while options and len(chosen) < len(EXTRA):

        def priority(i):
            penalty = 0.08 * (active[i][0] - floor)
            return np.log1p(6 * low[i]) + 0.4 * np.log1p(rms[i]) - penalty, -i

        take = max(options, key=priority)
        options.remove(take)
        point = active[take][1]
        chosen.append(point)
        register(point)
    # Give the first complementary shapes the longer searches. If only one
    # alternative was generated it still gets six independent random seeds.
    keys = sorted(EXTRA, key=lambda role: -EXTRA[role][1]["rounds"])
    return {key: chosen[i % len(chosen)] for i, key in enumerate(keys)}, len(chosen)


def batches(system):
    """Preserve the six search roles and run an identical fallback only once."""
    original, _ = origami.choose(system)
    pool, _ = folio.embed(system, count=24, seed=25147)
    novel, n = choose(system, original, pool)
    yield original, truss.CONFIG
    yield original, REPEAT
    if n:
        yield novel, EXTRA
