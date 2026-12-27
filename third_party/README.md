# Components included with Leyden

## Reduce

The full macOS and Linux downloads include `build/reduce`, built from the unmodified [Reduce source at 6749e64](https://github.com/rlabduke/reduce/tree/6749e64de95fd37bc552014c03a0ababba8a8ef3). It reports `reduce.4.17.261012`. The source archive includes the notices below. The [installation guide](../docs/installation.md#build-reduce-for-leyden) shows how to build this version.

This product includes software developed in the Richardson Lab at Duke University. It also includes software developed by the University of California, San Francisco.

[Notice](reduce/NOTICE) · [License](reduce/LICENSE) · [libpdb](reduce/libpdb/LICENSE.txt) · [toolclasses](reduce/toolclasses/LICENSE.txt) · [reduce_src](reduce/reduce_src/LICENSE.txt)

## AMBER charges

The [AMBER.DAT](pdb2pqr/AMBER.DAT) file comes from [PDB2PQR 3.8.0](https://pypi.org/project/pdb2pqr/3.8.0/). It is unmodified. See the [copyright and redistribution terms](pdb2pqr/COPYING). Leyden reads the table directly, so the Python environment needs no PDB2PQR installation.

The table’s SHA-256 digest is `bed91fdc2f3555bcdccf9040ce6fe3d1638e39f038ba3dae9b678b3cc94ccf38`. Leyden checks this digest before preparing a receptor.
