# Training Trim for box-only docking

The box-only command gets a receptor, a starting conformer of the query and six numbers defining the search box. [Passage](../../docking/refine/passage.py) ranks the resulting poses. The models described here were fitted on separate structures. For the timed CPU experiments and physical checks, see the [release comparison](../trim/COMPARISON.md).

## Which structures entered training?

The [roster](training/roster.jsonl.gz) lists 44,628 candidate examples from 10,587 PDB entries. It records the two complex IDs for each example, its protein accession, search budget, task and split. A redock uses the same complex twice. A cross-dock pairs two different structures of a protein. [Planning code](plan.py) assigns the whole accession to one split. The models use the following subsets of the fixed order.

| Model | Examples considered | Training | Validation | Omitted | Training poses |
|---|---:|---:|---:|---:|---:|
| [Sounder](training/sounder.json) | 12,800 | 9,294 | 3,468 | 38 | 1,140,817 |
| [Gannet](training/gannet.json) | 12,800 | 9,294 | 3,468 | 38 | 369,369 |
| [Helm](training/helm.json) | 19,200 | 12,966 | 4,745 | 1,489 | 70,931 |

Sounder and Gannet use the same examples, with 501 training accessions and 129 validation accessions. The graph model retains fewer poses per query. Training requires a usable candidate set with at least 24 poses. Helm additionally needs examples suitable for local displacement training. For instance, it excludes lists where no candidate in the first 24 comes within 4.6 Å. The [omissions](training/eligibility.json) are recorded for both tasks. All release benchmark cases count, including failures.

We excluded 3,291 PDB identifiers before building the roster. This includes all 2,437 distinct receptor and experimental reference structure IDs for the 2,772 benchmark cases. Check the split and numeric exports from the repository root with Python 3.11 or later. The second command compares both ends of every pair against the [benchmark entry index](https://github.com/slavanaprienko/docking-benchmarks/blob/22d906913bda78f3acb4683bff71ac641838d981/datasets/metadata/entries.csv).

```sh
python3 -m benchmarks.box.audit
python3 -m benchmarks.box.audit --baselines ../docking-benchmarks
```

This audit covers the new box-only models. It tests exact PDB IDs. The same protein or a related ligand can occur in a different structure. The [existing models](../../docs/models.md) have their own training records. We compared ranking strategies on the benchmark panels during development.

## What the models learn

1. [Generate candidates](generate.py) with the native search. Embed the query independently. Vary the training boxes and search budgets, including off-center boxes. Only the numerical bounds reach search and scoring. Select a mixture of leading poses and diverse alternatives before using the crystallographic coordinates to assign symmetry-aware errors.
2. [Sounder](learn.py) fits a ranking model on 585 features, including local interactions and agreement among alternative placements of the same atom. It uses 270 trees. The [portable evaluator](export.py) matched the fitted tree scores within 1.3 × 10⁻¹⁴ on 10,010 validation poses.
3. [Gannet](fit_gannet.py) compares a set of poses with a graph network. It learns both a ranking and which ligand atoms are well placed. That lets the model distinguish a displaced tail from a reversed core. We selected epoch 5 of 16 on external validation data.
4. [Helm](fit_helm.py) learns a local correction field. [Shearwater](../../docking/refine/shearwater.py) applies the predicted motion through translation, rotation and torsions about eligible single bonds. We selected epoch 15 of 16.
5. [Lanyard](lanyard.py) fits the relative weights of the existing neural ensemble, Sounder, Gannet and the initial rank. We split the external validation proteins into five groups, fit on four groups at a time, and predict the remaining group. We refit the production coefficients on all 3,468 validation examples after comparing the alternatives.

On the same external candidate lists, the existing nine-pose vote recovered 1,233 first poses within 2 Å. Expanding that vote to 24 candidates recovered 1,261. The fitted vote recovered 1,370. This [calibration experiment](training/calibration.json) measures geometry on external development examples before the final physical checks. Use the [release table](../trim/COMPARISON.md) for physically valid first-pose recovery.

## Recreate the fits

The records supply identifiers, splits, hyperparameters and numerical weights. To refit the models, prepare the source complexes locally using the [external corpus workflow](../cpu/frontier/README.md). Keep those structures and their licensing terms separate from this repository. Each `corpus/ID_LIGAND/` folder needs its prepared receptor, query, metadata and alignment inputs. The fitting commands below assume the [native refiner and CPU packages](../../docs/installation.md), Python 3.12, CPU PyTorch 2.9.1 and LightGBM 4.6.0. The released docking commands use NumPy and SciPy to evaluate the models.

```bash
D="$PWD/build/box-training"
mkdir -p "$D"
cp benchmarks/box/training/excluded.txt "$D/block.txt"
gzip -dc benchmarks/box/training/roster.jsonl.gz > "$D/roster.jsonl"
# Put the prepared complexes in "$D/corpus" before generating candidates.
python -m benchmarks.box.generate "$D" --limit 19200 --atoms 40 --workers 16

python -m benchmarks.box.learn "$D" "$D/rank12800" --upto 12800 \
  --trees 270 --interval 30 --minimum 140 --rate 0.056 --seed 4879 --threads 3
python -m benchmarks.box.export "$D" "$D/rank12800" "$D/sounder.npz"
python -m benchmarks.box.fit_gannet "$D" "$D/graph12800" --upto 12800 \
  --atom-dim 56 --pose-dim 112 --epochs 16 --lr 0.00125 --seed 911 --threads 3 --readers 3
python -m benchmarks.box.helm_data "$D" "$D/frames" --upto 19200
python -m benchmarks.box.fit_helm "$D" "$D/frames" "$D/helm19200" --upto 19200 \
  --width 96 --epochs 16 --batch 48 --threads 3 --readers 2
python -m benchmarks.box.compare "$D/baseline.npz" --root "$D" --upto 12800
python -m benchmarks.box.lanyard "$D/baseline.npz" "$D/rank12800" "$D/graph12800" > "$D/vote.json"
```

Check the accession counts, omissions and validation curves against [training](training/). Search and training can vary with compiler, hardware and package versions. The release verifies the hashes of the shipped exports before using them. A fresh fit writes separate files under `build/`.

## Evaluation code

[Clock](clock.py) times fresh commands, [collection](../trim/collect.py) extracts their first poses, and [judge](judge.py) scores those poses in a separate environment. The [reproduction guide](../trim/README.md#repeat-the-trim-runs) gives the exact commands. The other modules in this directory support development experiments. Only the [models loaded by Trim](../../docking/refine/passage.py) contribute to the released box-only profiles.
