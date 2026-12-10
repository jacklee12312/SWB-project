"""Public elapsed turns for an individual decision transition, including suspended choices."""
import numpy as np


def read_clock(obs,seat):
    turns=np.add(obs[:,21],obs[:,22],dtype=np.int16)
    active=np.where(obs[:,2]!=0,seat,1-seat)
    clipped=(obs[:,21]==255)|(obs[:,22]==255)
    return turns,active,clipped


def elapsed_turns(before,after,done):
    prior,prior_active,prior_clipped=before
    current,active,clipped=after
    gap=np.where(done,0,current-prior)
    if np.any((gap<0)|(gap>1)):
        raise ValueError("Expected at most one public turn start per nonterminal command")
    # A saturated per-seat count no longer increases. Native normal turn starts alternate active seats.
    missed=(~np.asarray(done,dtype=bool)) & (gap==0) & (prior_clipped|clipped) & (active!=prior_active)
    return np.where(missed,1,gap).astype(np.uint8)
