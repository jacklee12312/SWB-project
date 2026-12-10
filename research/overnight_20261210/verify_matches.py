"""Deterministic 1000-game paired API replay across the seven training decks."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from runtime import Matches, core_root

def verify(games, out, seed, version=4):
    width=49
    batch=Matches(seed,width,4,observation_version=version)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    native=[]
    for i,(a,b) in enumerate(batch.pairs):
        d1,d2=decks[a],decks[b]
        g=batch.core.Game(d1["card_ids"],d1["class_id"],d2["card_ids"],d2["class_id"],batch.seeds[i])
        g.set_pov_recording(True);g.reset(batch.seeds[i]);native.append(g)
    rng=np.random.default_rng(seed)
    count=decisions=0
    balance=collections.Counter();pairs=collections.Counter()
    digest=hashlib.sha256()
    while count<games:
        # One uniform legal action per live slot; the same action is checked on both APIs.
        actions=(rng.random(size=batch.mask.shape)*batch.mask).argmax(1).astype(np.int64)
        expected=[]
        for i,g in enumerate(native):
            observation=getattr(g,f'observation_v{version}')()
            assert g.mask()==batch.mask[i].tobytes() and observation==batch.obs[i].tobytes()
            assert g.decision_player==batch.seat[i] and batch.mask[i,actions[i]]
            r,done,truncated=g.step(int(actions[i]))
            expected.append((r,done or truncated))
        digest.update(actions.tobytes());digest.update(batch.obs.tobytes())
        batch.step(actions);decisions+=width
        for i,(r,done) in enumerate(expected):
            assert done==batch.done[i] and r==batch.reward[i]
            if done:
                balance[str(r)]+=1;pairs[str(batch.pairs[i])]+=1
                native[i].reset(batch.seeds[i]);count+=1
    assert len(pairs)==49
    result=dict(games=count,decisions=decisions,seed=seed,matchup_counts=dict(pairs),terminal_actor_reward=dict(balance),
                paired_observation_mask_seat_reward_mismatches=0,trajectory_sha256=digest.hexdigest())
    out.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--games",type=int,default=1000);p.add_argument("--seed",type=int,default=917);p.add_argument("--out",type=Path,required=True)
    p.add_argument('--observation-version',type=int,choices=(4,5,6,7,8,9),default=4)
    a=p.parse_args();verify(a.games,a.out,a.seed,a.observation_version)
