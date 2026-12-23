"""Prepare additional public PDB complexes from the existing human metadata inventory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory,NamedTemporaryFile
import csv,gzip,importlib.util,json,shutil,subprocess

import gemmi
import numpy as np

root=Path('build/frontier');source=Path('../bench-next');output=root/'extra-corpus';output.mkdir(exist_ok=True)
combined=root/'combined-corpus';combined.mkdir(exist_ok=True)
blocked=set(json.loads((root/'train-excluded.json').read_text())) | set((root/'aligndock/exclude.txt').read_text().splitlines())
existing={p.parent.name for p in Path('../sol_corpus/full').glob('*/coordinates.npz') if p.parent.name[:4] not in blocked}
spec=importlib.util.spec_from_file_location('corpus_preparation',Path('../sol_corpus/prepare.py').resolve())
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)


def component_file(component):
    path=source/'components'/f'{component}.cif'
    if path.exists():return path
    url=f'https://files.rcsb.org/ligands/download/{component}.cif'
    data=subprocess.check_output(["curl","-fsSL","--max-time","30",url],stderr=subprocess.PIPE)
    block=gemmi.cif.read_string(data.decode()).sole_block()
    if block.name.upper()!=component:raise ValueError('CCD identifier differs')
    with NamedTemporaryFile(dir=path.parent,delete=False)as stream:
        stream.write(data);partial=Path(stream.name)
    partial.replace(path)
    return path


def run(row):
    entry,component,accession=row['pdb'],row['ccd'],row['uniprot'];key=f'{entry}_{component}';dest=output/key
    if dest.exists():return key,'cached'
    assert entry not in blocked and key not in existing
    try:
        structure=source/'structures'/f'{entry}.cif.gz';ccd=component_file(component)
        with gzip.open(structure,'rt',encoding='utf-8')as stream:block=gemmi.cif.read_string(stream.read()).sole_block()
        if gemmi.cif.as_string(block.find_value('_entry.id')or '').upper()!=entry:raise ValueError('PDB identifier differs')
        kinds,taxonomy,accessions=prep.human_proteins(block,accession)
        model,atoms=prep.read_atoms(block);graph,names=prep.ccd_graph(ccd,component)
        copies,references,primary=prep.ligand_references(atoms,component,graph,names)
        xyz=np.asarray([m.GetConformer().GetPositions()for m in references]);assert np.isfinite(xyz).all()
        with TemporaryDirectory(dir=output) as tmp:
            where=Path(tmp)/key;where.mkdir();receptor=where/'receptor.cif';ligand=where/'ligand.cif'
            protein_count,ion_count=prep.write_receptor(receptor,entry,kinds,atoms);shutil.copyfile(ccd,ligand)
            np.savez_compressed(where/'coordinates.npz',references_A=xyz,ccd_names=list(names),ccd_elements=list(names.values()),primary_reference=primary)
            info=dict(entry=entry,component=component,accession=accession,release_date=row['release_date'],reference_index=primary,
                      references=len(references),ligand_copies=copies,center_A=xyz[primary].mean(0).tolist(),protein_atom_sites=protein_count,
                      metal_atom_sites=ion_count,source_model=model,heavy_atoms=len(names),source_taxonomy=taxonomy,accessions=accessions,
                      input_sha256=dict(source_mmcif_gz=prep.sha(structure),source_ccd=prep.sha(ccd),prepared_receptor=prep.sha(receptor)))
            prep.save(where/'preparation.json',info);where.rename(dest)
        link=combined/key
        if not link.exists():link.symlink_to(dest.resolve(),target_is_directory=True)
        return key,'ok',accession
    except Exception as error:
        return key,'excluded',str(error)


if __name__=='__main__':
    for key in sorted(existing):
        link=combined/key
        if not link.exists():link.symlink_to((Path('../sol_corpus/full')/key).resolve(),target_is_directory=True)
    raw={p.name.split('.')[0].upper()for p in (source/'structures').glob('*.cif.gz')};rows={}
    for row in csv.DictReader(open('../pdb_scope/candidates.tsv'),delimiter='\t'):
        key=row['pdb']+'_'+row['ccd']
        if row['pdb'] in raw and row['pdb'] not in blocked and key not in existing:rows[key]=row
    # Different chains of the same deposition and ligand yield a single case.
    manifest=sorted(rows.values(),key=lambda r:(r['uniprot'],r['pdb'],r['ccd']))
    (root/'extra-corpus-roster.json').write_text(json.dumps(manifest,indent=2))
    print('Additional source pairs',len(manifest),'excluded benchmark entries',len(blocked),flush=True)
    with ProcessPoolExecutor(2) as pool:
        for result in pool.map(run,manifest,chunksize=2):print(*result,flush=True)
