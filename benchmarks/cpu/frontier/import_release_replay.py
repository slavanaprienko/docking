"""Import completed packaged CLI runs for the pinned local verifiers."""

from pathlib import Path
import json
import time

from rdkit import Chem


ROOT = Path("build/frontier")
SOURCE = ROOT / "remote/results/trim014-replay"
OUTPUT = ROOT / "release-replay014"


def update():
    for receipt in (SOURCE / "runs").glob("*/*/trim/result.json"):
        directory = receipt.parent
        panel, key = directory.parent.parent.name, directory.parent.name
        target = OUTPUT / panel / key
        result_file = target / "result.json"
        if result_file.exists():
            continue
        result = json.loads(receipt.read_text())
        target.mkdir(parents=True, exist_ok=True)
        if result["status"] == 0:
            poses = directory / "out/poses/ligand-1-poses.sdf"
            if not poses.is_file():
                continue
            first = Chem.SDMolSupplier(str(poses))[0]
            if first is None:
                raise ValueError(f"Packaged run returned a malformed ligand for {panel}/{key}")
            Chem.MolToMolFile(first, str(target / "trim.sdf"))
        result_file.write_text(json.dumps(result))


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    while True:
        update()
        if (SOURCE / "REPLAY_SYNC_COMPLETE").exists():
            plan = json.loads((SOURCE / "campaign.json").read_text())
            results = list(OUTPUT.glob("*/*/result.json"))
            if len(results) != len(plan["roster"]):
                raise ValueError(f"Replay imported {len(results)} of {len(plan['roster'])} cases")
            (OUTPUT / "finished").touch()
            print("Imported", len(results), "packaged CLI attempts", flush=True)
            break
        time.sleep(15)
