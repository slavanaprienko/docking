# Potency ranking in five human nonkinase pockets

Adding the polar contact term changed equal-pocket mean Spearman correlation
from **0.098 to 0.085** on 430 measured compound–pocket pairs. The paired
change was **−0.014** with a 95% whole-pocket bootstrap interval from
−0.048 to 0.017. Three pockets improved and two declined. The primary
comparison fell short of the registered improvement criterion. The
independent-contact, displaced-pose and wrong-pocket controls did not
support attributing the result to polar replacement.

| Pocket | Rows | Energy reference | Energy plus polar contrast | Change |
|---|---:|---:|---:|---:|
| CBP | 44 | 0.444 | 0.474 | +0.030 |
| CTDS1 | 160 | −0.089 | −0.083 | +0.006 |
| MCL1 | 160 | 0.080 | 0.090 | +0.010 |
| T23O | 38 | −0.163 | −0.232 | −0.069 |
| TYDP1 | 28 | 0.221 | 0.176 | −0.044 |

The controls based on estimated logP and heavy-atom count had higher mean
correlations, **0.202** and **0.166**. Dividing the native first-pose score
by the square root of heavy-atom count gave **−0.051**. Vina's first-pose
energy gave **0.089** as a secondary comparison on the same 430 inputs.
The mean gain in measured pChEMBL for the top five relative to each
pocket's full measured mean was **0.150** for the polar contrast and
**0.301** for the energy reference. The top-five values describe shortlist
lift in these measured rows.

## Inputs and preparation

The retrospective cohort uses a measured subset of BayesBind v1.5
validation. The endpoint is within-pocket potency ranking against
replicate-mean pChEMBL. The dataset here contains 427 unique chemistry
inputs, 430 measured pairs and five assigned pockets. An unlabeled grid
over the same 427 chemistry inputs and five receptors supplied the
cross-pocket calibration. Results concern this measured subset and this
endpoint.

The pose selector was refit on the earlier human development bank of 905
complexes using the existing trainer. The purge removed connected
protein groups with study accessions or a matching chain under the
40% identity and 40 aligned exact-residue rule. It also removed exact
element-labeled heavy graphs, shared nonempty achiral scaffolds and
ligands with Morgan radius-two similarity of at least 0.50 to a query.
The study measurements did not enter the fit, pose selection or preparation
choices. All evaluated methods were sealed before the potency values
were opened.

The reference uses rank-weighted negative native energy of the first nine
learned modes. The primary arm adds a fixed weight of 0.25 on the relative
polar replacement score across pockets. Both reached 430 of 430 rows
and all 25 selected slots were covered. The preparation arms were
exploratory. The repaired and restrained-minimized receptors each
covered **28 of 430 rows**, all in TYDP1, and only five of their 25
selected slots had scores. Open Babel and Open Babel with PROPKA each
covered 428 rows. Dimorphite-DL covered 423. Unavailable rows remain in
the full denominators at a common lowest score.

Five pockets give little precision about transfer to other receptors.
The primary contrast's exact two-sided sign-flip probability was 0.5625.
Even the smallest possible two-sided value with five nonzero target
differences is 0.0625. Four of the five leave-one-pocket-out means
were negative. These potency results do not establish active/decoy
separation or performance on the official BayesBind endpoint.

## Inspect and reproduce

[pocket-metrics.csv](pocket-metrics.csv) records every method and pocket.
It includes intended, scored, failed and top-five covered counts, Spearman,
top-five lift, and one-log-gap concordance counts. Methods are labeled
as primary, reference, structural, native, ligand, secondary comparator,
or exploratory preparation. [paired-complete.csv](paired-complete.csv)
records the per-pocket intersections where both methods scored at least
two rows. A matched lift needs at least five rows.

[target-bootstrap.csv](target-bootstrap.csv) records the multiplicities
from 10,000 draws of five whole pockets with replacement, using seed 7120
and the displayed pocket order. The [summary](summary.json) gives the
aggregate methods, registered paired contrasts, intervals, leave-one-out
changes, and complete-case comparisons. The [provenance record](provenance.json)
pins both sealed source identities and the four export files.

```sh
python3 verify.py
python3 -m unittest discover -s . -v
```

The verifier recomputes the summaries and paired target intervals from the
exported aggregates. Add `--check-seed` in an environment with NumPy to
regenerate the bootstrap composition counts. Per-pocket Spearman, lift,
and concordance values come from the sealed aggregate result. Compound
identifiers, activities, structures, individual scores, and the raw
scaffold resampling inputs are outside this export.
