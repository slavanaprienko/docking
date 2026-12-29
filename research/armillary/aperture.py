"""Apply the same six-search comparison to Caliper's spatial measurements."""

from argparse import ArgumentParser
from pathlib import Path
from . import alidade, caliper, horizon, sunline


def run(kit, base, stage, workers):
    model = base / "aperture-fit.json"
    folder = base / "aperture"
    if stage == "measure":
        horizon.run(kit, base, workers, caliper.Box)
    elif stage == "fit":
        alidade.fit(kit, base, model, caliper.Box)
    elif stage == "predict":
        sunline.run(kit, base, model, folder, workers, caliper.Box)
    else:
        sunline.score(kit, base, model, folder, base / "aperture.json")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("stage", choices=("measure", "fit", "predict", "score"))
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
