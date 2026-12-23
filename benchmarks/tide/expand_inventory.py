"""Freeze and qualify new human cross-dock candidates using public metadata only."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


PDBE = "https://www.ebi.ac.uk/pdbe/search/pdb/select"
RCSB = "https://data.rcsb.org/graphql"
QUERY = ('tax_id:9606 AND number_of_polymer_entities:1 AND molecule_type:Protein '
         'AND experimental_method:"X-ray diffraction" AND resolution:[0.1 TO 2.5] '
         'AND bound_compound_weight:[180 TO 650] AND r_free:[0.05 TO 0.30] '
         'AND release_date:[2025-01-01T00:00:00Z TO *]')
FIELDS = ("pdb_id,entity_id,number_of_polymer_entities,chain_id,tax_id,molecule_type,molecule_name,"
          "uniprot_accession_best,bound_compound_id,bound_compound_weight,experimental_method,"
          "resolution,r_free,release_date,deposition_date")
RCSB_FIELDS = """rcsb_id rcsb_accession_info{initial_release_date} rcsb_entry_info{resolution_combined}
refine{ls_R_factor_R_free}
polymer_entities{rcsb_entity_source_organism{ncbi_taxonomy_id} rcsb_polymer_entity_container_identifiers{uniprot_ids auth_asym_ids}}
nonpolymer_entities{rcsb_nonpolymer_entity_container_identifiers{nonpolymer_comp_id}
nonpolymer_comp{chem_comp{id type formula formula_weight pdbx_release_status} rcsb_chem_comp_info{atom_count_heavy} rcsb_chem_comp_descriptor{SMILES_stereo}}
nonpolymer_entity_instances{rcsb_nonpolymer_entity_instance_container_identifiers{auth_asym_id auth_seq_id asym_id}
rcsb_nonpolymer_instance_validation_score{RSCC average_occupancy completeness alt_id}}}"""
COFACTORS = set("ATP ADP AMP GTP GDP GMP CTP UTP NAD NAI NAP NDP FAD FMN HEM HEC COA SAM SAH PLP TPP NAG NDG BMA MAN MAL SUC GLC GOL PEG PGE".split())


def request(endpoint, params):
    url = endpoint + "?" + urlencode(params)
    return json.loads(subprocess.check_output(["curl", "-fsSL", "--compressed", "--retry", "3", "--retry-max-time", "90",
                                               "--max-time", "45", "--user-agent", "Docking-temporal-metadata/1", url]))


def save(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def pdbe_snapshot(path):
    if path.is_file():
        data = json.loads(path.read_text())
        if data["query"] != QUERY or data["fields"] != FIELDS or len(data["docs"]) != data["numFound"]:
            raise ValueError("Unexpected PDBe snapshot")
        return data["docs"]
    docs, expected = [], None
    while expected is None or len(docs) < expected:
        result = request(PDBE, dict(q=QUERY, fl=FIELDS, start=len(docs), rows=1000, wt="json", sort="pdb_id asc,entity_id asc"))["response"]
        if expected is None:
            expected = result["numFound"]
        if result["numFound"] != expected or len(result["docs"]) != min(1000, expected - len(docs)):
            raise ValueError("Inconsistent PDBe pagination")
        docs.extend(result["docs"])
        time.sleep(0.7)
    save(path, dict(query=QUERY, fields=FIELDS, numFound=expected, fetched=datetime.now(timezone.utc).isoformat(), docs=docs))
    return docs


def entry_rows(docs, old, blocked, ledger=None):
    records = {}
    ledger = [] if ledger is None else ledger
    for row in old:
        entry = row["pdb"]
        if entry in blocked:
            status = "excluded_endpoint"
        elif row["protein_chain"] != "A" or row["candidate_ccds"] != "1":
            status = "archived_inventory_scope"
        else:
            records[entry] = dict(entry=entry, accession=row["uniprot"], released=row["release_date"], components=[row["ccd"]])
            status = "candidate_metadata"
        ledger.append(dict(entry=entry, source="archived_inventory", chain=row["protein_chain"], ccd=row["ccd"], status=status))
    for doc in docs:
        entry = doc["pdb_id"].upper()
        components = sorted({code for code, mass in zip(doc.get("bound_compound_id", ()), doc.get("bound_compound_weight", ()))
                             if 180 <= mass <= 650 and code not in COFACTORS})
        if entry in blocked:
            status = "excluded_endpoint"
        elif doc.get("tax_id") != [9606] or "A" not in doc.get("chain_id", ()) or len(doc.get("uniprot_accession_best", ())) != 1:
            status = "updated_inventory_scope"
        elif not components:
            status = "no_eligible_component"
        else:
            records[entry] = dict(entry=entry, accession=doc["uniprot_accession_best"][0],
                                  released=doc["release_date"][:10], components=components)
            status = "candidate_metadata"
        ledger.append(dict(entry=entry, source="updated_pdbe", status=status))
    return records


def potentially_paired(records, cutoff):
    groups = defaultdict(list)
    for row in records.values():
        groups[row["accession"]].append(row)
    candidates = set()
    for rows in groups.values():
        for query in rows:
            if query["released"] < cutoff:
                continue
            for donor in rows:
                if donor["released"] < query["released"] and any(a != b for a in donor["components"] for b in query["components"]):
                    candidates.update((query["entry"], donor["entry"]))
    return sorted(candidates)


def rcsb_snapshot(entries, directory):
    directory.mkdir(exist_ok=True)
    for offset in range(0, len(entries), 25):
        batch = entries[offset:offset + 25]
        query = "{entries(entry_ids:" + json.dumps(batch, separators=(",", ":")) + "){" + RCSB_FIELDS + "}}"
        name = hashlib.sha256(query.encode()).hexdigest()[:20] + ".json"
        path = directory / name
        if path.is_file():
            receipt = json.loads(path.read_text())
        else:
            result = request(RCSB, dict(query=query))
            if result.get("errors"):
                raise ValueError(result["errors"])
            receipt = dict(entries=batch, fetched=datetime.now(timezone.utc).isoformat(), result=result)
            save(path, receipt)
            time.sleep(0.7)
        if receipt["entries"] != batch:
            raise ValueError("Unexpected cached metadata batch")
        yield from (entry for entry in receipt["result"]["data"]["entries"] if entry is not None)


def ligand_quality(entry, metadata):
    """Verify independent source, resolution, and a specific chain-A ligand instance."""
    if metadata["rcsb_accession_info"]["initial_release_date"][:10] != entry["released"]:
        return [], "release_disagreement"
    proteins = metadata.get("polymer_entities") or []
    if len(proteins) != 1:
        return [], "polymer_scope"
    protein = proteins[0]
    ids = protein["rcsb_polymer_entity_container_identifiers"]
    taxa = {row["ncbi_taxonomy_id"] for row in protein.get("rcsb_entity_source_organism", [])}
    if taxa != {9606} or set(ids.get("uniprot_ids") or []) != {entry["accession"]} or "A" not in ids.get("auth_asym_ids", []):
        return [], "source_disagreement"
    resolution = min(metadata["rcsb_entry_info"].get("resolution_combined") or [99])
    rfree = min([row["ls_R_factor_R_free"] for row in metadata.get("refine") or [] if row.get("ls_R_factor_R_free") is not None] or [99])
    if not 0 < resolution <= 2.5 or not 0.05 <= rfree <= 0.30:
        return [], "entry_quality"
    result = []
    for entity in metadata.get("nonpolymer_entities") or []:
        code = entity["rcsb_nonpolymer_entity_container_identifiers"]["nonpolymer_comp_id"]
        if code not in entry["components"]:
            continue
        component = entity.get("nonpolymer_comp") or {}
        chem = component.get("chem_comp") or {}
        mass = chem.get("formula_weight") or 0
        if chem.get("pdbx_release_status") != "REL" or chem.get("type", "").lower() != "non-polymer" or not 180 <= mass <= 650:
            continue
        mol = Chem.MolFromSmiles((component.get("rcsb_chem_comp_descriptor") or {}).get("SMILES_stereo") or "")
        if mol is None or not 10 <= mol.GetNumHeavyAtoms() <= 55 or len(Chem.GetMolFrags(mol)) != 1:
            continue
        if sum(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()) < 5 or any(atom.GetSymbol() not in {"C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si"} for atom in mol.GetAtoms()):
            continue
        graph = Chem.MolToSmiles(mol, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or graph
        copies = []
        for instance in entity.get("nonpolymer_entity_instances") or []:
            ident = instance["rcsb_nonpolymer_entity_instance_container_identifiers"]
            if ident["auth_asym_id"] != "A":
                continue
            for score in instance.get("rcsb_nonpolymer_instance_validation_score") or []:
                rscc, occ, complete = (score.get(field) for field in ("RSCC", "average_occupancy", "completeness"))
                if rscc is None or occ is None or complete is None or rscc < 0.8 or occ < 0.9 or complete < 0.95 or score.get("alt_id") not in (None, "", "A", ".", "?"):
                    continue
                copies.append(dict(asym=ident["asym_id"], auth_seq=ident["auth_seq_id"], rscc=rscc, occupancy=occ, completeness=complete))
        if copies:
            copy = min(copies, key=lambda row: (-row["rscc"], -row["occupancy"], -row["completeness"], row["asym"]))
            result.append(dict(entry=entry["entry"], accession=entry["accession"], released=entry["released"], ccd=code,
                               graph=graph, scaffold=scaffold, resolution=resolution, r_free=rfree, **copy))
    return result, "eligible" if result else "no_qualified_ligand"


def quality_key(row):
    return (row["resolution"], row["r_free"], -row["rscc"], -row["occupancy"], row["entry"], row["ccd"])


def pair(ligands, cutoff, count, per_target, per_scaffold):
    """Choose donor chemistry by donor-only quality order, before structure alignment."""
    groups = defaultdict(list)
    for row in ligands:
        groups[row["accession"]].append(row)
    candidates, ledger = defaultdict(list), []
    for target, rows in sorted(groups.items()):
        donor_by_entry = {}
        for row in sorted(rows, key=quality_key):
            donor_by_entry.setdefault(row["entry"], row)
        queries = defaultdict(list)
        for row in rows:
            if row["released"] >= cutoff:
                queries[row["entry"]].append(row)
        for entry, options in sorted(queries.items()):
            query = min(options, key=quality_key)
            donors = [row for row in donor_by_entry.values() if row["released"] < query["released"]
                      and row["entry"] != entry and row["ccd"] != query["ccd"] and row["graph"] != query["graph"]]
            if donors:
                donor = min(donors, key=quality_key)
                candidates[target].append(dict(key=f"{entry}_{query['ccd']}", target=target, donor=donor, query=query))
            else:
                ledger.append(dict(entry=entry, status="no_earlier_distinct_donor"))
    for rows in candidates.values():
        rows.sort(key=lambda row: quality_key(row["query"]))
    counts, scaffolds, selected = Counter(), Counter(), []
    for index in range(max(map(len, candidates.values()), default=0)):
        for target, rows in sorted(candidates.items()):
            if index >= len(rows):
                continue
            row = rows[index]
            scaffold = row["query"]["scaffold"]
            if len(selected) >= count:
                status = "panel_cap"
            elif counts[target] >= per_target:
                status = "target_cap"
            elif scaffolds[scaffold] >= per_scaffold:
                status = "scaffold_cap"
            else:
                status = "candidate"
                counts[target] += 1
                scaffolds[scaffold] += 1
                selected.append(row)
            ledger.append(dict(entry=row["query"]["entry"], donor=row["donor"]["entry"], target=target, status=status))
    return selected, ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True, help="Archived PDBe/SIFTS candidates.tsv")
    parser.add_argument("--exclusions", type=Path, action="append", required=True, help="Endpoint group JSONs from PoseX expansion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cutoff", default="2026-01-01")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--per-target", type=int, default=8)
    parser.add_argument("--per-scaffold", type=int, default=3)
    args = parser.parse_args(argv)
    if min(args.count, args.per_target, args.per_scaffold) < 1:
        parser.error("Use positive caps")
    args.output.mkdir(parents=True, exist_ok=True)
    blocked = {entry for path in args.exclusions for ids in json.loads(path.read_text()).values() for entry in ids}
    docs = pdbe_snapshot(args.output / "pdbe-2025plus.json")
    inventory_ledger = []
    with args.inventory.open() as stream:
        records = entry_rows(docs, list(csv.DictReader(stream, delimiter="\t")), blocked, inventory_ledger)
    entries = potentially_paired(records, args.cutoff)
    preliminary = set(entries)
    inventory_ledger.extend(dict(entry=entry, source="temporal_pairing", status="metadata_pending" if entry in preliminary else "no_temporal_pair")
                            for entry in sorted(records))
    ligands, ledger, seen = [], [], set()
    for metadata in rcsb_snapshot(entries, args.output / "rcsb-metadata"):
        entry = metadata["rcsb_id"]
        seen.add(entry)
        qualified, status = ligand_quality(records[entry], metadata)
        ligands.extend(qualified)
        ledger.append(dict(entry=entry, status=status, qualified_ccds=[row["ccd"] for row in qualified]))
    ledger.extend(dict(entry=entry, status="missing_rcsb_metadata") for entry in sorted(set(entries) - seen))
    selected, pair_ledger = pair(ligands, args.cutoff, args.count, args.per_target, args.per_scaffold)
    roster = args.output / "candidate-roster.json"
    if roster.is_file() and json.loads(roster.read_text()) != selected:
        parser.error("The existing frozen candidate roster differs; choose a new output directory")
    for name, data in (("qualified-ligands.json", ligands), ("entry-ledger.json", ledger), ("candidate-roster.json", selected),
                       ("pair-ledger.json", pair_ledger), ("inventory-ledger.json", inventory_ledger)):
        save(args.output / name, data)
    receipt = dict(inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest(), blocked=len(blocked),
                   metadata_entries=len(entries), qualified_ligands=len(ligands), candidates=len(selected),
                   targets=len({row["target"] for row in selected}), scaffolds=len({row["query"]["scaffold"] for row in selected}),
                   cutoff=args.cutoff, per_target=args.per_target, per_scaffold=args.per_scaffold,
                   entry_outcomes=dict(Counter(row["status"] for row in ledger)), pair_outcomes=dict(Counter(row["status"] for row in pair_ledger)))
    save(args.output / "summary.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
