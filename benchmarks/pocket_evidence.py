#!/usr/bin/env python3
"""Archive public structural and assay evidence for a target UniProt accession."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from gzip import decompress
import json
from math import isfinite
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode, urljoin

from rdkit import Chem, rdBase

from ligand_preparation import prepare
from pocket_campaign import digest, write_json


CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/"
RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILES = "https://files.rcsb.org/"
BINDINGDB = "https://bindingdb.org/rest/getLigandsByUniprots"


def fetch(url, destination, unpack=False):
    """Retain each original response locally so partially fetched targets can resume."""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        response = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                                   "--retry", "2", "--max-time", "45", "--proto", "=https",
                                   "--user-agent", "Fixed-Dock-pocket-evidence/1.0", url], capture_output=True)
        if response.returncode:
            raise RuntimeError(f"Download failed ({response.stderr.decode(errors='replace').strip()})")
        data = response.stdout
        if not data and url.startswith(RCSB_SEARCH + "?"):
            data = b'{"total_count":0,"result_set":[]}'
        if unpack:
            data = decompress(data)
        if destination.suffix == ".cif" and not data.lstrip().startswith(b"data_"):
            raise ValueError(f"The response is not a CIF ({url})")
        if destination.suffix == ".json":
            json.loads(data)
        temporary = destination.with_suffix(".partial")
        temporary.write_bytes(data)
        temporary.replace(destination)
    return dict(url=url, path=str(destination), sha256=digest(destination))


def structure_ids(accession, output):
    reference = "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers."
    search = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            {"type": "terminal", "service": "text", "parameters": {
                "operator": "exact_match", "attribute": reference + field, "value": value}}
            for field, value in (("database_accession", accession), ("database_name", "UniProt"))
        ]},
        "return_type": "polymer_entity",
        "request_options": {"return_all_hits": True, "results_content_type": ["experimental"]},
    }
    path = output / "rcsb-search.json"
    source = fetch(RCSB_SEARCH + "?" + urlencode({"json": json.dumps(search)}), path)
    data = json.loads(path.read_text())
    entities = [row["identifier"] for row in data.get("result_set", [])]
    if len(entities) != data.get("total_count", len(entities)):
        raise ValueError("RCSB did not return all reported target entities")
    ids = sorted({item.split("_")[0].upper() for item in entities})
    if any(not re.fullmatch(r"[A-Z0-9]+", item) for item in ids):
        raise ValueError("Unexpected PDB accession in RCSB metadata")
    return ids, source


def pages(output, endpoint, key, filters, sources):
    url = CHEMBL + endpoint + ".json?" + urlencode({"limit": 1000, **filters})
    records = []
    page = 1
    seen = set()
    while url:
        if url in seen or not url.startswith(CHEMBL):
            raise ValueError(f"Invalid ChEMBL pagination for {endpoint}")
        seen.add(url)
        path = output / f"chembl-{endpoint}-{page}.json"
        record = fetch(url, path)
        sources.append(record)
        data = json.loads(path.read_text())
        records.extend(data[key])
        link = data["page_meta"]["next"]
        url = urljoin(CHEMBL, link) if link else None
        page += 1
    if len(records) != data["page_meta"]["total_count"]:
        raise ValueError(f"ChEMBL {endpoint} page counts disagree")
    return records


def active_molecules(activities, assays, active_limit, inactive_limit):
    by_molecule, statuses, smiles = defaultdict(list), defaultdict(set), {}
    retained = Counter()
    for row in activities:
        mid = row.get("molecule_chembl_id")
        if not mid:
            continue
        if row.get("canonical_smiles"):
            smiles[mid] = row["canonical_smiles"]
        assay = assays.get(row.get("assay_chembl_id"), {})
        direct = (assay.get("assay_type") == "B" and assay.get("confidence_score") == 9
                  and not assay.get("variant_sequence_accession") and not assay.get("variant_sequence_mutation"))
        quantitative = (row.get("standard_type") in ("Ki", "Kd", "IC50")
                        and row.get("standard_units") == "nM"
                        and row.get("data_validity_comment") in (None, "", "Manually validated"))
        label = "unclassified"
        value = float(row.get("standard_value") or "nan") if direct and quantitative else float("nan")
        relation = row.get("standard_relation")
        if isfinite(value) and value > 0:
            if value <= active_limit and relation in ("=", "<", "<="):
                label = "active"
            elif value >= inactive_limit and relation in ("=", ">", ">="):
                label = "inactive"
            else:
                label = "intermediate_or_censored"
            retained[row["standard_type"]] += 1
        statuses[mid].add(label)
        by_molecule[mid].append({"activity_id": row.get("activity_id"), "assay": row.get("assay_chembl_id"),
                                 "document": row.get("document_chembl_id"), "type": row.get("standard_type"),
                                 "value": row.get("standard_value"), "units": row.get("standard_units"),
                                 "relation": relation, "agreement": label})
    molecules = {}
    for mid, measures in sorted(by_molecule.items()):
        classified = statuses[mid] & {"active", "inactive"}
        label = "conflicted" if len(classified) == 2 else next(iter(classified), "unclassified")
        molecules[mid] = {"label": label, "smiles": smiles.get(mid), "activities": measures}
    return molecules, dict(retained)


def bindingdb_evidence(accession, molecules, output):
    path = output / "bindingdb.json"
    source = fetch(BINDINGDB + "?" + urlencode({"uniprot": accession, "response": "application/json"}), path)
    envelope = json.loads(path.read_text())
    # The service's JSON wrapper is currently spelled "getLindsByUniprotsResponse".
    response = next((v for k, v in envelope.items() if k.endswith("Response") and "affinities" in v), None)
    if response is None or not isinstance(response["affinities"], list):
        raise ValueError("Unexpected BindingDB response structure")
    rows = response["affinities"]
    compounds = defaultdict(list)
    for row in rows:
        compounds[row["monomerid"]].append(row)

    def connectivity(smiles):
        if smiles:
            with rdBase.BlockLogs():
                graph = Chem.MolFromSmiles(smiles)
            if graph is not None:
                return Chem.MolToInchiKey(graph)[:14]
        return ""

    chembl_keys = {connectivity(item["smiles"]) for item in molecules.values()} - {""}
    keys = {connectivity(items[0].get("smile")) for items in compounds.values()} - {""}
    write_json(output / "bindingdb-compounds.json", compounds)
    return source, dict(records=len(rows), monomer_ids=len(compounds), distinct_connectivity=len(keys),
                        chembl_overlap=len(keys & chembl_keys), additional_connectivity=len(keys - chembl_keys))


def harvest(args):
    accession = args.accession.upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}", accession):
        raise ValueError("Provide a UniProt accession")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    query = output / "query.json"
    identity = dict(accession=accession, active_limit_nM=args.active_nm, inactive_limit_nM=args.inactive_nm)
    if query.exists() and json.loads(query.read_text()) != identity:
        raise ValueError("The output directory already contains a different target query")
    write_json(query, identity)

    def get_structures():
        ids, search = structure_ids(accession, output)
        if args.metadata_only:
            return ids, search, [], {}
        loaded, failed = [], {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            requests = {entry: pool.submit(fetch, RCSB_FILES + f"download/{entry}.cif.gz",
                                             output / "structures" / f"{entry}.cif", True) for entry in ids}
            for entry, task in requests.items():
                try:
                    loaded.append(task.result())
                except (OSError, ValueError, RuntimeError) as error:
                    failed[entry] = str(error)
        return ids, search, loaded, failed

    with ThreadPoolExecutor(max_workers=2) as pool:
        structural = pool.submit(get_structures)
        uniprot = fetch(f"https://rest.uniprot.org/uniprotkb/{accession}.json", output / "uniprot.json")
        sources = [uniprot]
        found = pages(output, "target", "targets", {"target_components__accession": accession}, sources)
        targets = sorted({x["target_chembl_id"] for x in found if x["target_type"] == "SINGLE PROTEIN"
                          and any(t.get("accession") == accession for t in x.get("target_components", []))})
        filters = {"target_chembl_id__in": ",".join(targets)}
        if targets:
            activities = pages(output, "activity", "activities", filters, sources)
            assays = pages(output, "assay", "assays", filters, sources)
        else:
            activities, assays = [], []
        ids, search, structures, errors = structural.result()
    annotation = json.loads((output / "uniprot.json").read_text())
    write_json(output / "protein-annotations.json",
               {"accession": annotation.get("primaryAccession"), "features": annotation.get("features", []),
                "comments": annotation.get("comments", []), "sequence": annotation.get("sequence", {})})
    molecules, quantitative = active_molecules(activities, {a["assay_chembl_id"]: a for a in assays},
                                                args.active_nm, args.inactive_nm)
    write_json(output / "molecules.json", molecules)
    supplemental = None
    if args.bindingdb:
        source, supplemental = bindingdb_evidence(accession, molecules, output)
        sources.append(source)
    write_json(output / "evidence.json", dict(
        **identity, targets=targets, pdb_entries=ids, structures_downloaded=len(structures),
        failed_structures=errors, activity_records=len(activities), assay_records=len(assays),
        compounds=len(molecules), classifications=dict(Counter(x["label"] for x in molecules.values())),
        compounds_with_smiles=sum(x["smiles"] is not None for x in molecules.values()),
        comparable_measurements=quantitative, bindingdb=supplemental, sources=[*sources, search, *structures]))
    print(f"{accession} · {len(ids)} PDB entries · {len(activities)} activity records · {len(molecules)} compounds")
    if errors:
        raise RuntimeError(f"{len(errors)} structures could not be downloaded. Rerun to complete the archive.")
    if args.prepare_assays:
        prepare_assays(output, molecules, args.workers)


def fetch_components(catalog, output, workers):
    ids = json.loads(catalog.read_text())["pocket_component_ids"]
    if any(not re.fullmatch(r"[A-Z0-9]+", component) for component in ids):
        raise ValueError("The pocket catalog contains an invalid CCD component identifier")
    sources, errors = [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        requests = {component: pool.submit(fetch, RCSB_FILES + f"ligands/download/{component}.cif",
                                            output / "components" / f"{component}.cif") for component in ids}
        for component, task in requests.items():
            try:
                sources.append(task.result())
            except (OSError, ValueError, RuntimeError) as error:
                errors[component] = str(error)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "component-evidence.json", dict(catalog=str(catalog.resolve()),
               catalog_sha256=digest(catalog), sources=sources, failures=errors))
    print(f"{len(sources)}/{len(ids)} pocket component definitions archived")
    if errors:
        raise RuntimeError("Some CCD components could not be downloaded. Rerun to complete the archive.")


def prepare_assays(output, molecules, workers):
    folder = output / "assay-components"
    folder.mkdir(exist_ok=True)

    def embed(item):
        index, (id_, molecule) = item
        smiles = molecule["smiles"]
        if not smiles:
            return id_, None, "No standardized SMILES"
        path = folder / f"candidate_{index}.cif"
        if path.is_file():
            return id_, path, None
        with rdBase.BlockLogs():
            path, error = prepare((index, smiles, folder), embedding_iterations=64)
        return id_, path, error

    failures, prepared = {}, []
    temporary = output / "assay-library.partial"
    with ThreadPoolExecutor(max_workers=workers) as pool, temporary.open("wb") as library:
        for id_, path, error in pool.map(embed, enumerate(molecules.items(), 1)):
            if error:
                failures[id_] = error
                continue
            library.write(path.read_bytes() + b"\n")
            prepared.append(dict(molecule=id_, path=str(path), sha256=digest(path), label=molecules[id_]["label"]))
    temporary.replace(output / "assay-library.cif")
    write_json(output / "assay-library.json", {"prepared": prepared, "failures": failures})
    print(f"{len(prepared)}/{len(molecules)} ChEMBL compounds prepared")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--accession")
    target.add_argument("--components-from", type=Path, help="Fetch CCD definitions from a pocket catalog")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--active-nm", type=float, default=1000.)
    parser.add_argument("--inactive-nm", type=float, default=10000.)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--prepare-assays", action="store_true", help="Prepare every assay compound with a SMILES")
    parser.add_argument("--bindingdb", action="store_true", help="Also archive and cross-check BindingDB records")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0 < args.active_nm < args.inactive_nm < float("inf"):
        parser.error("Provide valid worker counts and potency cutoffs")
    try:
        if args.components_from:
            fetch_components(args.components_from, args.output.resolve(), args.workers)
        else:
            harvest(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"pocket-evidence: {exc}\n")


if __name__ == "__main__":
    main()
