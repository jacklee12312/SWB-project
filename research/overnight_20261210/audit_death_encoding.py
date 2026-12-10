"""Measure exactness and overhead of the optional 140-byte public-death input on seven decks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np
from runtime import Matches, core_root
from train import atomic_json

def measure(seed,trials,version):
    env=Matches(seed,49,4,observation_version=version)
    rng=np.random.default_rng(seed)
    target=trials*49;games=decisions=0
    digest=hashlib.sha256();stats=Counter();max_distinct=[0,0]
    interval=0.;relevant=0
    while games<target:
        act=(rng.random(size=env.mask.shape)*env.mask).argmax(1).astype(np.int64)
        digest.update(act.tobytes());digest.update(env.obs[:,:2816].tobytes())
        if version==5:
            for side in range(2):
                row=env.obs[:,2816+70*side:2886+70*side]
                if not np.all(row[:,0]==1):raise AssertionError("Incomplete opening")
                omitted=row[:,4].astype(int)+256*row[:,5].astype(int)
                present=np.count_nonzero(np.any(row[:,6:].reshape(-1,16,4)[:,:,:2]!=0,axis=-1),axis=1)
                maximum=np.max(present+omitted);max_distinct[side]=max(max_distinct[side],int(maximum))
                stats["directional_observations"]+=len(row)
                stats["omitted_identity"]+=int(np.count_nonzero(omitted))
                stats["unknown_or_saturated"]+=int(np.count_nonzero(row[:,1:4].any(1)))
                relevant+=int(np.count_nonzero(present))
        t=time.perf_counter();env.step(act);interval+=time.perf_counter()-t
        games+=int(env.done.sum());decisions+=len(act)
    return dict(version=version,seed=seed,games=games,decisions=decisions,step_seconds=interval,
                decisions_per_step_second=decisions/interval,digest=digest.hexdigest(),
                stats=dict(stats),nonempty_directional=relevant,max_distinct=max_distinct)

def main(out,trials):
    pairs=[]
    for seed,version_order in [(17033,(4,5)),(18491,(5,4)),(19173,(4,5)),(21657,(5,4))]:
        a,b=[measure(seed,trials,v) for v in version_order]
        assert (a["digest"],a["games"],a["decisions"])==(b["digest"],b["games"],b["decisions"])
        pairs.append(sorted([a,b],key=lambda r:r["version"]))
    ratios=[b["step_seconds"]/a["step_seconds"] for a,b in pairs]
    totals=Counter()
    for _,r in pairs:totals.update(r["stats"])
    atomic_json(out,dict(pairs=pairs,paired_step_time_ratios=ratios,median_ratio=statistics.median(ratios),
                         total_v5_games=sum(b["games"] for _,b in pairs),total_v5_decisions=sum(b["decisions"] for _,b in pairs),
                         counts=dict(totals),widths=[2816,2956],scope="Rust BatchEnv step including Python dispatch; same loaded binary, paired seed, alternating order. All PPO compute excluded."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--trials",type=int,default=12)
    a=p.parse_args();main(a.out,a.trials)
