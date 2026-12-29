# Included docking examples

Follow [installation](../docs/installation.md) and run from the source root with its Python environment activated. Use fresh output paths for each command.

## Saros

Saros, Truss and Jade use the [same three inputs](jade). The receptor is trypsin, the query is a benzamidine conformer generated from SMILES and the box defines the binding site.

```sh
./bin/docking saros examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json saros.sdf
```

Open `saros.sdf` and `examples/jade/receptor.pdb` in the same coordinate frame. To see what changes with the search and scoring method, run Truss and Jade below.

## Truss

In the [box-only CPU environment](../docs/installation.md#install-the-box-only-cpu-engines), dock benzamidine in trypsin. The inputs match the Saros example.

```sh
./bin/docking truss examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json truss.sdf
```

Open `truss.sdf` with `examples/jade/receptor.pdb`. Truss writes one pose. For an explanation of how Jade scores its own prediction, run the next example.

## Jade

Use the [box-only CPU environment](../docs/installation.md#install-the-box-only-cpu-engines) and run from the project root.

```sh
./bin/docking jade examples/jade/receptor.pdb examples/jade/query.sdf \
  examples/jade/box.json pose.sdf --explain decision.json
```

The [receptor](jade/receptor.pdb) contains chain A protein atoms from the bundled [trypsin structure 3PTB](../benchmarks/structures/3PTB.cif). The [benzamidine conformer](jade/query.sdf) comes from the first SMILES in [ligands.smi](ligands.smi), generated with RDKit ETKDGv3, seed 17, followed by MMFF minimization. The [20 Å box](jade/box.json) is centered on the known site. This example checks the installation. [Inspect the decision](../docs/workflows.md#jade-cpu-docking)

## Plumbline CPU

Dock benzamidine in a known trypsin pocket with Leyden. The protein and the query are separate inputs. The box dimensions are full lengths in ångströms.

```sh
./bin/docking plumbline leyden \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/leyden.sdf --explain > build/leyden.json
```

[Prepare the receptor once](../benchmarks/plumbline/galvani/README.md#reuse-a-receptor) if you plan to dock more queries. To compare against Sprit, keep the same inputs and change the profile.

```sh
./bin/docking plumbline sprit \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --ligand benchmarks/components/BEN.cif \
  --center -1.759 14.461 16.916 --size 20 20 20 \
  --out build/sprit.sdf --explain > build/sprit.json
```

This uses the 100-parameter profile. [Try another profile](../docs/workflows.md#plumbline-cpu-docking) with the same box and a fresh output path. Read the ordered poses from the SDF and inspect the decision in the JSON.

## Trim CPU

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --threads 4 --out-dir build/example-trim
```

The six SMILES in `ligands.smi` include benzamidine, the observed ligand in this trypsin structure. Treat this as an installation check. The default profile is Deep. Open `build/example-trim/scores.tsv` and load the poses with the included receptor. See [CPU outputs](../docs/command-reference.md#refine-a-shortlist).

Use the same library to compare profiles. This example keeps the three-model vote while reducing native search effort.

```sh
./bin/docking cpu --profile cruise --search-budget sixteenth \
  --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --modes 1 --threads 1 --out-dir build/example-cruise
```

The [four-profile workflow](../docs/workflows.md#trim-cpu-docking) compares all four defaults. See the [CPU profile tables](../benchmarks/trim/COMPARISON.md) for accuracy and time per command in both modes.

For a known box with no positioned site ligand, use the same receptor and supply the box coordinates.

```sh
./bin/docking cpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --center -1.7591 14.4610 16.9158 --size 20 20 20 \
  --ligand examples/ligands.smi --threads 4 --out-dir build/example-trim-box
```

The ordinary box workflow uses wide ranking by default. For a new ligand with an independently positioned site ligand, pass `--site earlier-binder.sdf`.

## Mooring GPU

On a system with CUDA-enabled PyTorch:

```sh
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --out-dir build/example-mooring
```

Mooring uses the deposited ligand's shape to help rank query poses. The benzamidine query demonstrates output handling, with the deposited query geometry already supplied as the site prior. Check `scores.tsv` and `run.json`, then inspect the ranked SDF files. For new ligands, provide an earlier bound ligand as the site. See the [GPU input guide](../docking/gpu/README.md).

## Earlier co-crystals and receptor states

```sh
python examples/pocket_demo.py --precision --threads 2 --out-dir build/ca-demo
```

The demonstration calibrates two human carbonic anhydrase II pockets, predicts nine compounds and combines the poses. Inspect `ensemble/ensemble.tsv` to identify which receptor generated each pose. The observed template ligands are included in the example query library; this demonstration is for checking output and interface behavior. See [the prepared-pocket workflow](../docs/preparation.md#calibrate-a-pocket-for-precision-ranking).

`ca2-sites.json` and `ca2-campaign.json` are inputs for the optional [receptor-state and campaign research workflows](../docs/workflows.md#compare-receptor-states). The `toy-assay.tsv` and `toy-library.tsv` files have invented activity labels and energies for testing the [screening tools](../docs/workflows.md#rank-an-unlabeled-library-with-measured-controls).
