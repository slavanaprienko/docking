"""Estimate local side-chain adaptation energies for a fixed ligand pose."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

_BACKBONE = frozenset(('N','CA','C','O','OXT'))
_CHI2 = dict(ARG='CG', ASN='CG', ASP='CG', GLN='CG', GLU='CG', HIS='CG', ILE='CG1', LEU='CG', LYS='CG', MET='CG', PHE='CG', TRP='CG', TYR='CG')
_FLEXIBLE = frozenset((*_CHI2, 'SER', 'CYS', 'THR', 'VAL'))


@dataclass(frozen=True)
class Rotamers:
    rows: np.ndarray
    prior: np.ndarray


def rotation(axis, angle):
    axis = axis / np.linalg.norm(axis)
    x,y,z=axis
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)*np.cos(angle)+(1-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*skew


def rotate(rows,first,second,selected,angle):
    result=rows.copy()
    center=rows[first,:3]
    matrix=rotation(rows[second,:3]-center,angle)
    result[selected,:3]=(rows[selected,:3]-center)@matrix.T+center
    result[selected,3:6]=rows[selected,3:6]@matrix.T
    return result


def distal(rows,first,second,backbone):
    # Covalent connectivity of one already resolved residue, without crossing
    # the rotated bond or changing the backbone.
    distances=cdist(rows[:,:3],rows[:,:3])
    bonds=(distances>.5)&(distances<1.94)
    bonds[first,second]=bonds[second,first]=False
    visited={second};pending=[second]
    for node in pending:
        for other in np.flatnonzero(bonds[node]):
            if other not in visited:
                visited.add(int(other));pending.append(int(other))
    if visited&backbone:return np.empty(0,dtype=int)
    return np.array(sorted(visited-{second}),dtype=int)


def _clash(rows,other):
    distance=cdist(rows[:,:3],other[:,:3]);radii=rows[:,6,None]+other[None,:,6]
    overlap=np.maximum(0.,.84*radii-distance)
    return float(np.square(overlap).sum())


def prepare(protein,atom_info,residues,poses):
    """Construct small, strain-penalized side-chain ensembles near the candidates."""
    groups=defaultdict(list)
    for i,atom in enumerate(atom_info):
        if atom['residue'] in _FLEXIBLE:groups[int(residues[i])].append(i)
    xyz=np.asarray(poses).reshape(-1,3);result=[]
    for residue,indices in groups.items():
        record=[atom_info[i]for i in indices];names=[a['name']for a in record]
        if 'CA'not in names or 'CB'not in names:continue
        rows=protein[indices];side=np.array([i for i,n in enumerate(names)if n not in _BACKBONE],dtype=int)
        if len(side)<2 or cdist(rows[side,:3],xyz).min()>5.5:continue
        backbone={i for i,n in enumerate(names)if n in _BACKBONE};ca,cb=names.index('CA'),names.index('CB')
        move=distal(rows,ca,cb,backbone)
        if not len(move):continue
        other=protein[residues!=residue];near=cdist(other[:,:3],rows[side,:3]).min(1)<8.
        other=other[near]
        base=_clash(rows[side],other) if len(other)else 0.
        alternatives=[];prior=[]
        chi2=_CHI2.get(record[0]['residue']);second=names.index(chi2)if chi2 in names else None
        move2=distal(rows,cb,second,backbone)if second is not None else np.empty(0,dtype=int)
        for first_angle in (0.,-2*np.pi/3,2*np.pi/3):
            first=rotate(rows,ca,cb,move,first_angle)if first_angle else rows
            for second_angle in ((0.,-2*np.pi/3,2*np.pi/3)if len(move2)else (0.,)):
                variant=rotate(first,cb,second,move2,second_angle)if second_angle else first
                cost=(max(0.,_clash(variant[side],other)-base)*3. if len(other)else 0.)+.7*(bool(first_angle)+bool(second_angle))
                if cost<=8.:
                    alternatives.append(variant[side]);prior.append(cost)
        if len(alternatives)>1:result.append(Rotamers(np.stack(alternatives),np.asarray(prior)))
    return result


def interaction(ligand,rotamers):
    rows=rotamers.rows
    difference=ligand[:,None,:,None,:3]-rows[None,:,None,:,:3]
    distance=np.maximum(.1,np.linalg.norm(difference,axis=-1))
    direction=difference/distance[...,None]
    gap=distance-ligand[:,None,:,None,6]-rows[None,:,None,:,6]
    steric=4.*np.square(np.maximum(0.,-gap-.50))
    hydro=-.45*ligand[:,None,:,None,7]*rows[None,:,None,:,7]*np.exp(-.5*((gap-.2)/.7)**2)
    compatible=(ligand[:,None,:,None,8]*rows[None,:,None,:,9]+ligand[:,None,:,None,9]*rows[None,:,None,:,8])>0
    lig_axis=-np.sum(direction*ligand[:,None,:,None,3:6],axis=-1)
    rec_axis=np.sum(direction*rows[None,:,None,:,3:6],axis=-1)
    ligand_dir=np.where(np.linalg.norm(ligand[:,None,:,None,3:6],axis=-1)>.15,np.clip(.5+.5*lig_axis,0,1),1.)
    receptor_dir=np.where(np.linalg.norm(rows[None,:,None,:,3:6],axis=-1)>.15,np.clip(.5+.5*rec_axis,0,1),1.)
    hbond=-1.6*compatible*ligand_dir*receptor_dir*np.exp(-.5*((distance-2.9)/.45)**2)
    charge=ligand[:,None,:,None,10]*rows[None,:,None,:,10]*np.exp(-distance/5)/(distance+.2)
    return (steric+hydro+hbond+charge).sum((2,3))+rotamers.prior[None]


def adaptation(encoded):
    """Return attainable side-chain energy improvement, excluding backbone motion."""
    ensembles=prepare(encoded.protein,encoded.atom_info,encoded.residues,encoded.ligand[...,:3])
    gain=np.zeros(len(encoded.ligand))
    for residue in ensembles:
        energy=interaction(encoded.ligand,residue)
        gain+=np.maximum(0.,energy[:,0]-energy.min(1))
    return gain,len(ensembles)
