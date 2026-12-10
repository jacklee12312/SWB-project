"""Greedy or seeded categorical deployment of a frozen policy on a legal action set."""
import math
import numpy as np
import torch


def select(logits,mask,temperature,streams):
    if not math.isfinite(temperature) or temperature<0:raise ValueError("Temperature must be finite and nonnegative")
    valid=logits.masked_fill(~mask,-torch.inf)
    if temperature==0:return valid.argmax(-1).cpu().numpy()
    p=(valid.double()/temperature).softmax(-1).cpu().numpy()
    allowed=mask.cpu().numpy()
    choices=[]
    for row,ma,rng in zip(p,allowed,streams):
        ids=np.flatnonzero(ma)
        if len(ids)==1:
            choices.append(ids[0]);continue
        cdf=np.cumsum(row[ids]);cdf[-1]=1.
        choices.append(ids[np.searchsorted(cdf,rng.random(),side="right")])
    return np.array(choices,dtype=np.int64)
