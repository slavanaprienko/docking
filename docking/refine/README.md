# Trim — CPU docking

Trim predicts poses for one ligand or a library in a known pocket. It runs on a CPU. The four profiles share the native C++ search, a learned archive score and a bounded local correction called Fender.

| Profile | Native budget | How it chooses a pose |
|---|---:|---|
| `sprint` | 1/32 | Use the native ranking and adjust for the shape and elements of a positioned site molecule when available |
| `scout` | 1/8 | Rescore with protein–ligand interaction features, tree models and a learned coordinate shift |
| `cruise` | 1/4 | Add a neural shortlist and a three-model vote |
| `deep` (default) | Full | Add conformers guided by the site molecule for flexible queries |

The fraction controls the initial search effort. It does not scale the time spent preparing inputs or ranking poses. [Compare all measured budgets](../../benchmarks/pareto/COMPARISON.md) · [See the contribution of each ranking step](../../benchmarks/pareto/COMPONENTS.md).

Run `./bin/docking profiles` to see measured accuracy and time for the presets. Use `./bin/docking profiles --frontier` to compare the best tradeoffs across all 24 search and ranking combinations. The [command reference](../../docs/command-reference.md#compare-cpu-profiles) explains how to filter by mean time.

## Run Trim

```sh
./bin/docking cpu --receptor protein.pdb --site bound.sdf \
  --ligand library.smi --threads 4 --out-dir build/trim-run
```

Use the [installation guide](../../docs/installation.md) to build the executable and the [CPU workflow](../../docs/workflows.md#trim-cpu-docking) for single ligands, library screening and explicit search boxes.

Deep uses Weft for queries with at least four RDKit rotatable bonds. Weft aligns matching pieces of the two molecules and adds up to four conformers. If generation exceeds 60 seconds, Trim keeps the original input and uses Spinnaker. Cruise and Deep also use Spinnaker on less flexible queries in occupied pockets. With only a box, Scout, Cruise and Deep consider the full candidate set for rescoring.

In Cruise and Deep, two Ballast models and Rigging compare up to nine candidates. The winning pose moves to first place before Fender runs. Setting `--modes 1` still allows the models to compare the shortlist. The default native seed is 17. Weft uses its own fixed seed of 17.

Use `--profile` to change the profile or `--search-budget` to keep the same ranking method while changing the search. For example, `--profile cruise --search-budget sixteenth` runs the neural vote on a smaller search. Use `--box-only` with a site molecule to measure how the same search bounds work without its shape or elements. The separate `--pocket`, `--inlay` and alternate `--method` workflows have their own scoring rules.

The five [CPU requirements](../../benchmarks/requirements-cpu.txt) cover all four bundled profiles. [Tiller](tiller.py) evaluates the neural networks and [Quay](quay.py) evaluates the trees directly. For the original checkpoint readers and training tools, use the [research environment](../../docs/installation.md#verify).

## Implementation

| Component | Location | Role |
|---|---|---|
| Native search | [`src/`](../../src/) | Conformer search, interaction fields, torsional and rigid-body optimization |
| CPU interface | [`__main__.py`](__main__.py), [`profiles.py`](profiles.py) | Input preparation, profile selection and output |
| Sprint | [`sprint.py`](sprint.py) | Select from the native archive with optional site guidance |
| Candidate ranking | [`frontier.py`](frontier.py), [`quay.py`](quay.py), [`spinnaker.py`](spinnaker.py), [`physics/`](physics/) | Physical interaction features and learned candidate ordering |
| Conditioned conformers | [`weft.py`](weft.py), [`conditioning.py`](conditioning.py) | Independent search frames inferred from the site marker |
| Final selection | [`accurate.py`](accurate.py), [`context.py`](context.py), [`tiller.py`](tiller.py) | Compute the votes and promote the winning pose |
| Site guidance | [`rosette.py`](rosette.py) | Geometry of the independently bound site molecule |
| Physical correction | [`fender.py`](fender.py), [`rigid/`](rigid/) | Local pose and strain adjustments |

See the [same-host comparison](../../benchmarks/pareto/COMPARISON.md) for other CPU engines and the [model inventory](../../docs/models.md) for training and parameter counts.
