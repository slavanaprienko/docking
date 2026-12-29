# Cassini · let the local correction influence the search

On the five Headwaters training folds, adding the contact potential fitted to displacements to the first placement score increased the number of leading spatial votes within 2 Å from 2,051 to 2,100. The protein-group mean fell from 60.33% to 59.34%. Using the displacement to move the final ligand improved the count at 1 Å. Could the two uses work together if we let placements move **before deciding which ones can vote**?

## A paired comparison

Reconstruct all six searches from the frozen archives. Keep the original score and the alternative Syzygy fit that uses the same Libration potential as the final correction. Count the alternative as 609 extra coefficients and one multiplier. Check that its remaining 1,944 coefficients are exactly the multiplier times the shared array. Every deployed function must stay within the [original budget](PLAN.md).

Use up to 48 positions per score and the union of the two lists. For a movement experiment, give those positions one step of the potential followed by the clearance check. Recompute the contact descriptors at the changed coordinates. The search record provides the same history and strain estimates in every experiment. Do not use an experimental distance to decide what moves, which list to consult or which pose to keep.

Test three mechanisms separately.

* **New preferences.** Rank the original placements by either score and by the average of their standardized scores. Compare spatial voting with equal weight for each of the two probability distributions.
* **Moving votes.** Keep the original ranking and let support follow the new coordinates. Compare counting near neighbors before and after displacement. Then allow the recalculated contact energies to change which placements qualify.
* **Agreement.** Preserve both the original and moved placements as alternatives. Test how much agreement crosses the two score lists, giving each list equal mass. Compare picking the most supported placement with retaining the original top five alternatives and changing only which proposal leads.

Use the original correction, selector and fixed Balance decision wherever applicable. Require an exact reproduction of unmodified Truss and Balance on all 4,469 examples. Record the number of moved proposals. Compare final geometry with both baselines. Run the full physical tests on the case and protein-group leaders among variants improving both Balance measures. If none improve both, publish the geometric results and keep the stronger prior candidate. Never replace an earlier physical result by a geometry-only comparison.

