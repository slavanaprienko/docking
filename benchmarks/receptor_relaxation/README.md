# Optional receptor relaxation

Prepare a selected standard protein receptor for Fixed Dock from a PDB or mmCIF file and a known pocket center. The tool preserves the input coordinate frame and records the source-to-output chain and residue mapping. It is an optional research workflow. The native CLI and defaults require no OpenMM installation.

Install the optional packages in a separate environment. The workflow was developed with Python 3.12, Gemmi 0.7, OpenMM 8.6.1 and PDBFixer 1.12.0.

```sh
conda create -n fixed-dock-receptor -c conda-forge python=3.12 numpy gemmi openmm pdbfixer
conda activate fixed-dock-receptor
```

Run from the project root. `--chain` uses the input **author chain ID** and can be repeated. Supply the center in Å in the input coordinate frame. The destination must be a new directory.

```sh
python benchmarks/receptor_relaxation/prepare.py \
    --receptor receptor.cif --chain A --center 10 20 30 \
    --out-dir receptor-preparation
```

The same command accepts PDB inputs. A deposited ligand can be excluded from a holo receptor explicitly, by author chain, author sequence identifier including any insertion code, and component name. For example, `--omit-heterogen A:501:LIG` selects that single residue. The omission option rejects metal-containing groups, declared covalent connections and heterogens within 1.95 Å of a selected protein heavy atom. The quality report identifies unresolved or unsupported residues. Supply the center independently of any omitted component.

Outputs are `original.cif`, `repaired.cif`, `minimized.cif` when accepted, and `quality.json`. Use the same center when docking each variant. The output CIFs have all selected protein fragments, so omit the native `--chain` filter unless intentionally docking only one output fragment. The mapping in `quality.json` connects every output label chain and sequence number to its original author residue and chosen alternate. Use `--no-minimization` to stop at hydrogen and side-chain repair.

```sh
build/fixed-dock --receptor receptor-preparation/minimized.cif \
    --ligand component.cif --center 10 20 30 --size 20 20 20 --threads 1 --seed 1 \
    --out-dir docking
```

The CLI returns a nonzero status when input checks fail, repair fails, or a requested minimization fails its numerical or geometry gates. Valid earlier stage files remain. The report records their status, preparation diagnostics and checksums. A repaired file is a preminimization intermediate and can contain severe heavy-atom overlaps. Repair-only mode reports such overlaps and returns nonzero. A failed minimization generates no `minimized.cif`.

## Reproduce a BRD4 comparison

The supplied [3MXF structure](https://www.rcsb.org/structure/3MXF) contains a bound ligand and several small nonprotein molecules. The example removes those six named residues explicitly. Use the example's chain, pocket and exclusions only with that file.

```sh
python benchmarks/receptor_relaxation/prepare.py \
  --receptor benchmarks/structures/3MXF.cif --chain A \
  --center 28.751 15.826 -2.335 \
  --omit-heterogen A:1:JQ1 --omit-heterogen A:169:IOD \
  --omit-heterogen A:170:EDO --omit-heterogen A:2:EDO \
  --omit-heterogen A:3:EDO --omit-heterogen A:171:DMS \
  --out-dir build/brd4-ready
```

Check `build/brd4-ready/quality.json`. In the local CPU run the observed atoms near the pocket moved about 0.11 Å RMSD in the accepted minimized structure. Both the repaired and minimized receptors passed the heavy-atom overlap check. If your preparation passes, keep the same box, ligand and seed for all three searches.

```sh
for variant in original repaired minimized
do
  build/fixed-dock --receptor "build/brd4-ready/$variant.cif" \
    --ligand benchmarks/components/JQ1.cif \
    --center 28.751 15.826 -2.335 --size 20 20 20 \
    --threads 1 --seed 1 --pose-ranker benchmarks/weights/pose-pool.fdpose \
    --out "build/brd4-$variant.cif" || break
done
```

The example produced nine poses per receptor. That verifies the handoff to the docking engine. In a separate [38-complex comparison](../results/preparation/README.md#receptor-relaxation), minimization did not improve first-pose recovery. Keep the original receptor as a control.

## Preparation and limits

The first coordinate model is used. Protein alternates are chosen per residue by summed occupancy and label order. The tool checks each observed backbone and separates a peptide gap only if the C–N distance is at least 2.2 Å and both observed ends are more than 12 Å from the center. Each fragment is independently terminated. Missing residues and backbone atoms are not rebuilt. Standard side-chain atoms and terminal oxygen are completed with PDBFixer. Unambiguous observed Cys sulfur pairs at 1.80–2.25 Å define cystine links. Other covalent links involving selected protein and nonstandard protein chemistry require separate preparation. Explicitly selected chains control the receptor, and excluded polymer residues are listed in the report.

Observed waters are omitted and recorded. A supported single-atom metal ion more than 16 Å from the center and more than 4 Å from all observed protein heavy atoms may be kept at its original coordinates in the docking CIFs while excluded from the OpenMM system. The 4 Å clearance is checked again after repair and minimization. Other metals, metal-bearing groups and unacknowledged nonprotein components require a separate workflow.

OpenMM adds hydrogens at pH 7 with a fixed random seed on one CPU thread. This uses standard protonation and local histidine placement. The native histidine annotation records the resulting variant. Severe H overlaps trigger deterministic H-only reseeding. The optional minimization uses restrained AMBER ff14SB with OBC2 implicit solvent, a 1.2 nm nonperiodic cutoff and 1.27 nm⁻¹ screening. Observed backbone and distal heavy atoms use 5,000 kJ mol⁻¹ nm⁻² restraints. Observed pocket side chains within 8 Å use 1,000 kJ mol⁻¹ nm⁻². Acceptance checks the restrained energy, force RMS, hydrogen geometry, severe heavy overlaps below 1.6 Å, peptide geometry, spectator clearance and observed-frame displacement. The protocol does not place cofactors, model metal coordination, choose protonation from experimental pKa data or search for a different receptor conformation.

Run the local fixture tests in the optional environment.

```sh
python -m unittest discover -s benchmarks/receptor_relaxation -p 'test_*.py'
```
