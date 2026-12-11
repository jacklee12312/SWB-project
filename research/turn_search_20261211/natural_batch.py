"""Natural four-card, all-keep BatchEnv with the native terminal signal preserved."""
import numpy as np
from runtime import Matches

class NaturalBatch(Matches):
    def __init__(self,*args,**kwargs):
        replay=kwargs.get("replay")
        super().__init__(*args,**kwargs)
        if replay is None:self.keep(np.arange(self.n))
        if (self.obs[:,978]&1).any():raise RuntimeError("Formal episode exposed a mulligan")

    def keep(self,indices):
        if not len(indices):return
        done=self.done[indices].copy();reward=self.reward[indices].copy()
        runs=np.split(indices,np.where(np.diff(indices)>1)[0]+1)
        for _ in range(2):
            if not (self.obs[indices,978]&1).all() or not self.mask[indices,45].all():
                raise RuntimeError("Unexpected redraw state")
            for run in runs:
                self._advance(np.full(len(run),45,np.int64),int(run[0]),int(run[-1])+1)
            for i in indices:self.actions[i].append(45)
        if (self.obs[indices,978]&1).any():raise RuntimeError("Opening did not complete")
        self.done[indices]=done;self.reward[indices]=reward

    def step(self,actions):
        super().step(actions)
        self.keep(np.flatnonzero(self.done))

