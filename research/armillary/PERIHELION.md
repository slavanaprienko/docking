# Perihelion · fit the correction at the point of use

Libration learned from measured poses and from the search pool before any orientation was chosen. At prediction time it acts on a different distribution. Truss has already applied a spatial vote and its first correction. The current question is whether the remaining displacement is predictable from nearby examples at this later stage.

## Does the source of the displacement matter?

Train on placements produced by the existing nested procedure. For a fitting case in block B and an eventual prediction in block A, the archive provides coordinates obtained by fitting upstream weights on the permitted intersection of A and B. Check that every such placement carries those exclusions and reproduces the registered symmetry-aware distance. Use the first five proposals from the unmodified six searches. Do not use a first pose chosen by a selector fitted on its own case.

Fit the 1,944 terms to three targets. The first uses the proposed first mode, the second uses all five, and the third emphasizes cases near 2 Å. Weight different examples from the same complex to share a single vote. Ignore targets beyond 3.5 Å. Compare fitting the late corrections alone with shrinkage toward the previously learned correction. Include a separate comparison of the two regularizers on the same targets. One vector suffices at prediction time in each comparison.

A second question is how to use a predicted displacement. An incorrect correction to the entire ligand can easily overwhelm a useful change to one flexible end. Compare the original full displacement, its rigid part alone, a reduced step and two damped steps. Use the same original Libration model as a control for the motion choices.

## What counts as an improvement?

Hold the five-orientation ring decision constant. Freeze each output on the original five training folds and report the geometry including Truss and the earlier ring plus Libration combination. A new correction must exceed that combination on both 2 Å case count and 2 Å protein-group recovery to earn another complete physical comparison. If several pass, keep the case and group leaders, breaking ties by the other metric, then the 1 Å count and finally name. Require exact agreement with the previous coordinates on controls. Repeat all 20 checks for changed poses that could meet the endpoint. Keep the [overall decision rule](PLAN.md) unchanged.
