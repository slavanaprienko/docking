"""Search effort depends on the input ligand's number of free torsions."""

STANDARD = dict(seed=17, breadth=128, rounds=4, limit=96, spacing=0.58)


def budget(settings, torsions):
    settings = settings.copy()
    schedule = settings.pop("schedule", "constant")
    if set(settings) != set(STANDARD):
        raise ValueError("Incomplete search specification")
    if schedule == "adaptive":
        if torsions >= 9:
            settings.update(breadth=320, rounds=8, limit=144, spacing=0.48)
        elif torsions >= 5:
            settings.update(breadth=224, rounds=6, limit=128, spacing=0.52)
    elif schedule != "constant":
        raise ValueError("Unknown Rill schedule")
    return settings
