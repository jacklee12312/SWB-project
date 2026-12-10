"""Count the new own-hand fields along fixed seven-deck action traces."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib

import numpy as np

from runtime import core_root, Matches, sha
from train import atomic_json


def run(path,out):
    bank=np.load(path);trials=int(bank["trials"]);pairs=[(i,j) for i in range(7) for j in range(7)]
    env=Matches(int(bank["seed"]),len(pairs),3,pairs=pairs,observation_version=6)
    completed=np.zeros(len(pairs),int);counts=Counter();games=set();slots=Counter();digest=hashlib.sha256()
    for moves in bank["actions"]:
        live=completed<trials
        hand=env.obs[:,1152:1260].reshape(len(pairs),9,12)
        tmp=(hand[:,:,5]>0).any(1);diff=(hand[:,:,10:12]!=0).any((1,2))
        assert not (diff&~tmp).any()
        for key,indicator in (("decisions",live),("with_temporary_cost",tmp),("with_changed_projection",diff)):
            counts[key]+=int((live&indicator).sum())
        for i in np.flatnonzero(live&diff):
            games.add((int(i),int(completed[i])))
            slots.update(tuple(map(int,entry)) for entry in hand[i,:,10:12] if entry.any())
        digest.update(env.mask.tobytes());digest.update(env.seat.tobytes())
        env.step(moves.astype(np.int64));completed+=env.done
        digest.update(env.done.tobytes());digest.update(env.reward.tobytes())
    assert np.all(completed>=trials) and digest.hexdigest()==str(bank["legal_actors_terminals_rewards_sha256"])
    atomic_json(out,dict(games=len(pairs)*trials,counts=dict(counts),games_with_change=len(games),agent=str(bank["agent"]),
        changed_slot_values={str(k):v for k,v in slots.items()},trace=path.name,trace_sha=sha(path),
        binding=sha(core_root()/"python/swb_core.pyd"),matched_legal_actors_terminals_rewards=digest.hexdigest(),
        scope="Natural exposure conditional on the seven fixed decks, this behavior, and these complete games."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.out)
