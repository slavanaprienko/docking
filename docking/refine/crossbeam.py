"""Predict whether replacing a shortlist's first pose will improve recovery."""
from functools import lru_cache
from pathlib import Path
import numpy as np


def pairs(features):
    values=np.asarray(features,dtype=np.float32)
    first=np.broadcast_to(values[0],values[1:].shape)
    alternative=values[1:]
    return np.ascontiguousarray(np.column_stack((first,alternative,alternative-first,np.abs(alternative-first))),dtype=np.float32)


@lru_cache(maxsize=4)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def alternatives(path,features,kind):
    if len(features)<2:return np.empty(0)
    values=load(str(Path(path).resolve())).predict(pairs(features),num_threads=1)
    if kind=='multiclass':return values[:,2]-values[:,0]
    return values


def choose(path,features,kind,threshold):
    values=alternatives(path,features,kind)
    if not len(values):return 0
    best=int(np.argmax(values))
    return best+1 if values[best]>threshold else 0
