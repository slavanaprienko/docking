"""Map a research pose back to its prepared query for archive comparisons."""


def posex_query_graph(query_path, predicted_path):
    """Original PoseX classic-control mapping: atomic numbers and connectivity."""
    from rdkit import Chem

    def graph(molecule):
        builder = Chem.RWMol()
        for atom in molecule.GetAtoms():
            builder.AddAtom(Chem.Atom(atom.GetAtomicNum()))
        for bond in molecule.GetBonds():
            builder.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
        return builder.GetMol()

    query = Chem.SDMolSupplier(str(query_path))[0]
    prediction = Chem.SDMolSupplier(str(predicted_path), sanitize=False, removeHs=False)[0]
    if query is None or prediction is None:
        raise ValueError("Unreadable PoseX query or first prediction")
    prediction = Chem.RemoveHs(prediction, sanitize=False)
    if prediction.GetNumAtoms() != query.GetNumAtoms() or prediction.GetNumBonds() != query.GetNumBonds():
        raise ValueError("PoseX prediction and query graph sizes differ")
    match = graph(prediction).GetSubstructMatch(graph(query))
    if len(match) != query.GetNumAtoms():
        raise ValueError("PoseX prediction cannot be mapped to the query graph")
    for i, j in enumerate(match):
        query.GetConformer().SetAtomPosition(i, prediction.GetConformer().GetAtomPosition(j))
    return query
