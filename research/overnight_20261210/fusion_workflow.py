"""Compare the raw and cancellation-aware policy on the same native BatchEnv API."""
from collections import Counter
import hashlib
import numpy as np

from fusion_cycle_policy import FusionCycleMemory
from runtime import Matches


def action_description(view,mask,action):
    kind=int(view[1808+8*action])
    if kind==12:
        return {"type":"begin_fusion"}
    if kind==8 and view[978]&2:
        remaining=np.flatnonzero(np.frombuffer(mask,dtype=np.uint8,count=16,offset=45))
        if len(remaining) and action==45+int(remaining[-1]):
            return {"type":"choose","option":{"option_id":"fusion:cancel"}}
    return {"type":"other"}


class FusionMatches(Matches):
    def __init__(self,seed,n,threads,*,workflow,**kwargs):
        if workflow not in ("control","guarded") or kwargs.get("anti_loop",False):
            raise ValueError("This study requires raw engine legality")
        self.guarded=workflow=="guarded"
        self.memories=[[FusionCycleMemory(),FusionCycleMemory()] for _ in range(n)]
        self.excluded=[set() for _ in range(n)]
        self.metrics=Counter()
        kwargs["observation_version"]=6
        super().__init__(seed,n,threads,**kwargs)
        self.metrics.clear()

    @property
    def policy_mask(self):
        if not self.guarded:return self.mask
        result=self.mask.copy()
        for i,blocked in enumerate(self.excluded):
            if blocked:result[i,list(blocked)]=0
        return result

    def _advance(self,actions,start,end):
        if self.guarded and any(int(a) in self.excluded[i] for i,a in enumerate(actions,start)):
            raise ValueError("Selected a suppressed policy candidate")
        previous=self.seat[start:end].copy()
        kinds=self.obs[np.arange(start,end),1808+8*actions]
        for i,(action,seat,kind) in enumerate(zip(actions,previous,kinds),start):
            move=int(action)
            memory=self.memories[i][seat]
            if self.excluded[i]:
                self.metrics["eligible_visits"]+=1
                if move in self.excluded[i]:
                    self.metrics["confirmed_begin_reselected"]+=1
            if kind==12 or memory.opening is not None:
                desc=action_description(self.obs[i],self.mask[i],move)
                if kind==12:self.metrics["begin"]+=1
                if desc.get("option"):self.metrics["immediate_cancel"]+=1
                memory.observe_own_move(self.obs[i].tobytes(),self.mask[i].tobytes(),move,desc)
        super()._advance(actions,start,end)
        for i in range(start,end):
            self.excluded[i]=set()
            if self.done[i]:
                self.memories[i]=[FusionCycleMemory(),FusionCycleMemory()]
                continue
            memory=self.memories[i][self.seat[i]]
            if memory.cancelled is None and memory.blocked_key is None:continue
            cancelled=memory.cancelled
            view=self.obs[i].tobytes();mask=self.mask[i].tobytes()
            blocked=memory.considered(view,mask)
            if cancelled is not None and cancelled[0]==(view,mask):self.metrics["confirmed_returns"]+=1
            if blocked and len(blocked)<int(self.mask[i].sum()):self.excluded[i]=blocked

    def digest(self):
        h=hashlib.sha256(super().digest().encode())
        h.update(self.policy_mask.tobytes())
        for pair in self.memories:
            for memory in pair:
                h.update(repr((memory.opening,memory.cancelled,memory.blocked_key,sorted(memory.blocked))).encode())
        return h.hexdigest()
