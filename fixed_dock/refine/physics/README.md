# Fixed Dock physics features

The feature basis describes receptor contacts for poses in a supplied Cartesian frame. It returns 890 float64 values per pose. `NAMES` gives the stable column order and `FAMILIES` identifies the 600 radial, 100 polar, 60 burial and 130 angular terms. `ROLES` gives the atom role order. Distances use Å. Contact terms use a 7 Å center-distance cutoff and a smooth transition from 6 to 7 Å.

```python
from fixed_dock.refine.physics import encode
from fixed_dock.refine.rigid._native import library

encoded = encode(receptor_cif, ligand_ccd, heavy_atom_names, xyz_A, native=library(), chain="A")
matrix = encoded.matrix()
other_matrix = encoded.with_poses(other_xyz_A).matrix()
```

Use prepared receptor mmCIF and the CCD component supplied to docking. The pose atom axis follows the given heavy-atom names. A single `[N,3]` pose and a `[K,N,3]` batch are accepted. Leave `chain` unset to use the available protein chains and associated native metal sites. `atom_info` retains the original labeled and author residue identities.

`compute(protein, ligand, p_types, l_types, residues, native=…)` consumes typed rows directly. An atom row has position, three directional components, radius, hydrophobicity, donor, acceptor and signed charge. The direction of a ligand atom is the normalized sum of unit directions away from heavy bonded neighbors. Protein directions and chemical properties come from native Fixed Dock typing. Equivalent residue IDs define which receptor contacts share a residue for the angular and competition terms.

The physics symbols come from `fixed-dock-rigid`. The `native` argument accepts a loaded library, its path, or `None` to use the standard library lookup. From the checkout root, the bundled test uses the installed rigid library and the trypsin and benzamidine example.

```sh
python -B -m unittest -v fixed_dock.refine.physics.test_physics
```
