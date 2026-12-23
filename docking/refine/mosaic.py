"""Score candidate poses using Gaussian shape, chemical environments and receptor contacts."""
import numpy as np
from scipy.spatial.distance import cdist

from .rosette import neighborhoods


def score(poses, elements, marker, marker_elements, receptor=None, receptor_roles=None):
    """Return three smooth similarity signals for each candidate pose.

    The marker is the separate site's positioned heavy atoms and elements.
    No query reference conformation or ligand identity is required.
    """
    poses = np.asarray(poses, dtype=float)
    z = np.asarray(elements)
    site_z = np.asarray(marker_elements)
    q = neighborhoods(poses[0], z)
    site = neighborhoods(marker, site_z)
    environment = cdist(q, site, "sqeuclidean")
    chemistry = np.exp(-0.45 * np.log1p(environment) - 1.1 * (z[:, None] != site_z))
    q_self = np.exp(-cdist(poses[0], poses[0], "sqeuclidean") / 3.2)
    s_self = np.exp(-cdist(marker, marker, "sqeuclidean") / 3.2)
    normal = q_self.sum() + s_self.sum()
    q_chem = q_self * np.exp(-1.1 * (z[:, None] != z))
    s_chem = s_self * np.exp(-1.1 * (site_z[:, None] != site_z))
    chem_normal = q_chem.sum() + s_chem.sum()
    if receptor is not None:
        close = cdist(receptor, marker).min(1) <= 6
        receptor = receptor[close]
        roles = receptor_roles[close]
        contact_weight = np.where(np.isin(roles, (2, 3, 4, 5, 6, 7)), 1.6, 1.)
        reference_contact = np.exp(-0.5 * ((cdist(receptor, marker).min(1) - 3.4) / 1.4)**2)
    result = np.empty((len(poses), 3))
    batch = max(1, 131072 // (len(z) * len(marker)))
    for start in range(0, len(poses), batch):
        part = poses[start:start+batch]
        spatial = np.exp(-cdist(part.reshape(-1, 3), marker, "sqeuclidean").reshape(len(part), len(z), len(marker)) / 3.2)
        cross = spatial.sum((1, 2))
        chem_cross = (spatial * chemistry).sum((1, 2))
        result[start:start+len(part), 0] = cross / np.maximum(normal-cross, 1e-6)
        result[start:start+len(part), 1] = chem_cross / np.maximum(chem_normal-chem_cross, 1e-6)
        if receptor is None or not len(receptor):
            result[start:start+len(part), 2] = result[start:start+len(part), 0]
        else:
            distance = cdist(part.reshape(-1, 3), receptor).reshape(len(part), len(z), len(receptor)).min(1)
            contacts = np.exp(-.5 * ((distance-3.4)/1.4)**2)
            common = (np.minimum(reference_contact, contacts) * contact_weight).sum(1)
            total = (np.maximum(reference_contact, contacts) * contact_weight).sum(1)
            result[start:start+len(part), 2] = common / np.maximum(total, 1e-6)
    return result
