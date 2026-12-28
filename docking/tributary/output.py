"""Write the selected heavy-atom graph in the receptor coordinate frame."""

from rdkit import Chem


def positioned(molecule, points):
    if molecule.GetNumAtoms() != len(points):
        raise ValueError("Coordinate count differs from query")
    m = Chem.Mol(molecule)
    conf = m.GetConformer()
    for i, (x, y, z) in enumerate(points):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    conf.Set3D(True)
    return m


def as_sdf(molecule, points, *, rank=1, score=None, engine="rill"):
    m = positioned(molecule, points)
    # Keep the graph and stereochemistry. Do not propagate arbitrary SDF fields.
    block = Chem.MolToMolBlock(m)
    fields = {"engine": engine, "rank": rank}
    if score is not None:
        fields["pose_score"] = format(float(score), ".10g")
    return block + "".join(f">  <{k}>\n{v}\n\n" for k, v in fields.items()) + "$$$$\n"
