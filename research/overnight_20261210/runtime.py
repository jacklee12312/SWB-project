"""Match scheduling, buffers, and exact action-history reconstruction of BatchEnv slots."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np


def core_root():
    return Path(os.environ["SWB_CORE_ROOT"]).resolve()


def load_engine():
    root=core_root()
    location=str(root/"python")
    if location not in sys.path:
        sys.path.insert(0,location)
    import swb_core
    swb_core.load_bundle(str(root/"data/bundle.json"))
    if getattr(swb_core,"OBS_V4_SIZE",None)!=2816:
        raise RuntimeError("The research v4 binding is required")
    return swb_core


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def deck_pairs(n, decks, rotation=0):
    return [((i+rotation)%len(decks),((i//len(decks))+i+1+rotation)%len(decks)) for i in range(n)]


class Matches:
    def __init__(self,seed,n,threads,pairs=None,replay=None,anti_loop=False,seeds=None,observation_version=4,deck_definitions=None,minimum_observation_version=4):
        observation_version=max(observation_version,minimum_observation_version)
        self.core=load_engine()
        self.decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes()) if deck_definitions is None else deck_definitions
        self.n=n
        self.pairs=deck_pairs(n,self.decks) if pairs is None else list(pairs)
        self.anti_loop=anti_loop
        args=[]
        for a,b in self.pairs:
            da,db=self.decks[a],self.decks[b]
            args.append((da["card_ids"],da["class_id"],db["card_ids"],db["class_id"]))
        self.seeds=list(replay["seeds"]) if replay else (list(seeds) if seeds is not None else [seed*100003+i for i in range(n)])
        if len(self.seeds)!=n or len(self.pairs)!=n:
            raise ValueError("Each slot requires one deck pair and seed")
        self.games=self.core.BatchEnv(args,self.seeds,threads)
        self.observation_version=observation_version
        if observation_version not in (4,5,6,7,8,9):raise ValueError('Expected observation version 4 through 9')
        width=getattr(self.core,f"OBS_V{observation_version}_SIZE")
        self.obs=np.zeros((n,width),np.uint8)
        self.mask=np.zeros((n,112),np.uint8)
        self.oracle=np.zeros((n,256),np.uint8)  # native ABI scratch only
        self.seat=np.zeros(n,np.uint8)
        self.done=np.zeros(n,np.uint8)
        self.reward=np.zeros(n,np.float32)
        self.actions=[[] for _ in range(n)]
        self.games.reset_rl_into(self.obs.ravel(),self.oracle.ravel(),self.mask.ravel(),self.seat,
                                 anti_loop=anti_loop,observation_version=self.observation_version)
        self.check()
        if replay:
            for i,history in enumerate(replay["actions"]):
                for act in history:
                    self._advance(np.array([act],np.int64),i,i+1)
                    if self.done[i]:
                        raise RuntimeError("Checkpoint action history crossed episode boundary")
                self.actions[i]=list(history)
            if self.digest()!=replay["digest"]:
                raise RuntimeError("Checkpoint reconstruction diverged")

    def check(self):
        errors=self.games.errors()
        if any(errors) or not self.mask.any(axis=1).all():
            raise RuntimeError(f"Invalid batch state, errors={errors}")

    def digest(self):
        h=hashlib.sha256()
        for array in (self.obs,self.mask,self.seat):
            h.update(array.tobytes())
        return h.hexdigest()

    def _advance(self,actions,start,end):
        sl=slice(start,end)
        self.games.step_rl_into(actions,self.obs[sl].ravel(),self.oracle[sl].ravel(),
                                self.mask[sl].ravel(),self.reward[sl],self.done[sl],self.seat[sl],
                                start=start,end=end,anti_loop=self.anti_loop,observation_version=self.observation_version)
        self.check()

    def step(self,actions):
        self._advance(actions,0,self.n)
        for i,(act,done) in enumerate(zip(actions.tolist(),self.done.tolist())):
            if done:
                self.seeds[i]=(self.seeds[i]+self.n) % (1<<64)
                self.actions[i].clear()
            else:
                self.actions[i].append(act)

    def state(self):
        return {"seeds":self.seeds,"actions":self.actions,"digest":self.digest()}
