# Mooring GPU docking

Mooring runs flexible ligand search, Contest neural pose scoring and coordinate repair on CUDA. A positioned site shape contributes to the final ranking. Input preparation, receptor typing and some ranking features run on the CPU.

Follow the [installation guide](../../docs/installation.md#set-up-cuda-for-mooring), including the native refiner build and CUDA-enabled PyTorch environment. From the source root, run:

```sh
. build/.venv/bin/activate
./bin/docking gpu --receptor benchmarks/structures/3PTB.cif --chain A \
  --cocrystal-instance C --ligand examples/ligands.smi \
  --out-dir build/mooring-example
```

The deposited benzamidine coordinates define the site. Its own SMILES is included in the six-ligand example, making this a demonstration of input and output handling. For a prospective docking, use a different ligand already observed in the pocket to define its shape. If only a pocket center is known, use [Trim CPU](../../docs/workflows.md#trim-cpu-docking).

## Rerank with Lodestar

Add `--lodestar` to either GPU example to reproduce the ranking mode in the first GPU row. Lodestar uses the heavy atoms of a previously bound ligand to infer connectivity and match its scaffold to the query. It scores how well matching atoms overlap in the receptor frame. It never moves the candidate poses. The mode is recorded in `run.json`.

A match needs at least eight atoms and 35% coverage of the two molecules combined, counting the matched atoms in both. The search skips ambiguous matches with more than 32 mappings per molecule. If no match qualifies or the two-second search times out, the Mooring scores stand. Timing and RDKit version can affect matching. Use a reference molecule whose binding mode is relevant to the query.

## Use your own structures

Supply a receptor PDB or mmCIF and a single positioned site ligand in SDF, MOL or PDB format. The site coordinates must be in the receptor's frame, in Å. Mooring uses them to define the pocket center and to calculate overlap with the occupied region and its contacts. An unpositioned SMILES or a newly embedded conformer cannot define the site's location and orientation. For a known ligand in a deposited receptor, use `--cocrystal-instance` with its mmCIF label chain or its author chain and residue (for example `A:123`) instead of the site file. SDF and MOL site files retain all supplied atom positions, including explicit hydrogens. PDB and co-crystal selections use occupied heavy-atom sites.

```sh
./bin/docking gpu --receptor receptor.pdb --chain A --site earlier-binder.sdf \
  --ligand library.sdf --modes 5 --out-dir build/library-poses
```

Use `--ligand` repeatedly for multiple input files or `--smiles` for individual queries. The default output contains up to nine poses per query, and `--modes` accepts values from 1 to 40. `--keep-prepared` retains the converted input files. `--regenerate-3d` regenerates the query's starting geometry. `--scores-only` omits pose files. Mooring uses inferred protonation (`--ligand-protonation infer` by default). `--ligand-protonation auto` rejects input records marked with supplied protonation. Run `./bin/docking gpu --help` for the exact options.

The method uses a fixed search budget of 1,024 starts, 80 steps and up to 40 candidate poses. It considers up to 17 starting shapes, including the input, and repairs the resulting coordinates. It uses eight placement trials, a 10 Å search radius and seed 17. The number of ligands and the molecular size affect the runtime.

## Inspect outputs

- `scores.tsv` identifies the input molecules, statuses, counts and output paths.
- `poses/ligand-N-poses.sdf` contains the retained poses of each molecule, ordered by `rank`. Each record reports `pose_score`, `contest_score`, `site_overlap` and `search_energy`. Open with the receptor in the same coordinate frame.
- `run.json` records the device and settings.

The pose score combines standardized Contest scores with a mean-centered site overlap term, weighted by six. The site term combines contact overlap with two measures of spatial overlap. Higher combined scores favor a pose within its candidate pool. They depend on the other poses of the query and have no calibration to binding affinity or library-level activity ranking.

## Check the CUDA environment

```sh
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

For development or compatibility tests without an NVIDIA GPU, `--device torch-cpu` runs the same method using CPU PyTorch. The fixed search budget can make this slow. The ordinary CPU docking workflow is `./bin/docking cpu`.

## Earlier GPU research

The previous GPU interface, `python -m docking.native --device cuda`, uses the 0.10.0 search and ranking procedure. Its [release guide](https://github.com/slavanaprienko/docking/blob/v0.10.0/docking/gpu/README.md), [CLI comparison](../../benchmarks/gpu/CLI.md), and [batched screening experiment](../../benchmarks/gpu/FLEX_SCREEN.md) describe earlier workloads. See [GPU research records](../../benchmarks/gpu/) for other experimental methods and their settings.

For development of the geometry and ranking components, run `python -m unittest -v docking.gpu.test_geometry` in the built source environment.
