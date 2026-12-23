"""Export only prepared benchmark inputs and saved predictions for remote inference."""

from io import BytesIO
from pathlib import Path
import json
import tarfile

import numpy as np

from docking.site import site_coordinates


ROOT = Path("build/frontier")


def add_bytes(archive, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, BytesIO(payload))


def export(destination):
    roster = json.loads((ROOT / "roster.json").read_text())
    roster.extend(dict(panel="posex", key=key, site=1)
                  for key in json.loads(Path("../harbor/roster.json").read_text()))
    included = []
    with tarfile.open(destination, "w:gz", compresslevel=3) as archive:
        for row in roster:
            panel, key = row["panel"], row["key"]
            source = ROOT / "full-pools" / panel / key
            prefix = f"allowed/{panel}/{key}"
            if not all((source / name).is_file() for name in
                       ("receptor.cif", "ligand.cif", "poses.sdf", "ranking.jsonl")):
                continue
            for name in ("receptor.cif", "ligand.cif", "poses.sdf", "ranking.jsonl"):
                archive.add(source / name, arcname=f"{prefix}/{name}")
            if row["site"]:
                if panel == "posex":
                    site_path = Path("../harbor/cases") / key[:4] / key[:4] / (key[:4] + "_ligand.sdf")
                else:
                    site_path = ROOT / "inputs" / panel / key / "site.sdf"
                points, elements = site_coordinates(site_path, with_elements=True)
                payload = BytesIO()
                np.savez_compressed(payload, points=np.asarray(points), elements=np.asarray(elements))
                add_bytes(archive, f"{prefix}/marker.npz", payload.getvalue())
            released = ROOT / "released" / panel / key
            available = all((released / name).is_file() for name in ("poses.sdf", "ranking.jsonl"))
            if available:
                for name in ("poses.sdf", "ranking.jsonl"):
                    archive.add(released / name, arcname=f"{prefix}/released/{name}")
            included.append(dict(panel=panel, key=key, site=bool(row["site"]), released=available))
        add_bytes(archive, "allowed/roster.json", json.dumps(included).encode())
    print("exported", len(included), "cases to", destination, flush=True)


if __name__ == "__main__":
    export(ROOT / "remote" / "ballast-inputs.tgz")
