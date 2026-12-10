"""Compare equivalent outcome clocks on the very same complete native self-play trajectories."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib

import numpy as np

from runtime import Matches,core_root,sha
from train import atomic_json


def summaries(rows):
    out={}
    for k in ("commands","handoffs","turns","forced","terminal_command_weight","terminal_handoff_weight","terminal_turn_weight"):
        values=np.array([r[k] for r in rows]);out[k]=dict(mean=float(values.mean()),p10=float(np.quantile(values,.1)),
            median=float(np.median(values)),p90=float(np.quantile(values,.9)))
    return out


def run(path,out):
    with np.load(path) as bank:
        schedule=bank["actions"];seed=int(bank["seed"]);trials=int(bank["trials"]);behavior=str(bank["agent"])
        signature=str(bank["legal_actors_terminals_rewards_sha256"])
    pairs=[(i,j) for i in range(7) for j in range(7)];env=Matches(seed,49,3,pairs=pairs,observation_version=6)
    seats=[[] for _ in pairs];turns=[[] for _ in pairs];masks=[[] for _ in pairs];main=[[] for _ in pairs]
    rows=[];completed=np.zeros(49,int);digest=hashlib.sha256();draws=0;decisions=0
    for moves in schedule:
        digest.update(env.mask.tobytes());digest.update(env.seat.tobytes())
        live=np.flatnonzero(completed<trials);eligible=env.mask.sum(1)>1;whose=env.seat.copy()
        for j in live:
            seats[j].append(int(whose[j]));turns[j].append(int(env.obs[j,21])+int(env.obs[j,22]));masks[j].append(bool(eligible[j]))
            main[j].append(bool(eligible[j] and env.mask[j,0] and env.obs[j,21]>0))
        env.step(moves.astype(np.int64));digest.update(env.done.tobytes());digest.update(env.reward.tobytes())
        for j in live:
            if not env.done[j]:continue
            decisions+=len(seats[j]);draws+=env.reward[j]==0
            for viewer in (0,1):
                index=next((i for i,(seat,ok) in enumerate(zip(seats[j],main[j])) if seat==viewer and ok),None)
                if index is None:continue
                actors=np.asarray(seats[j][index:]);clock=np.asarray(turns[j][index:]);legal=masks[j][index:]
                n=len(actors)-1;hand=int(np.count_nonzero(np.diff(actors)));t=int(clock[-1]-clock[0])
                assert np.all(np.diff(clock)>=0) and 0<=t<=n
                score=0 if env.reward[j]==0 else (1 if (env.reward[j]>0)==(viewer==whose[j]) else -1)
                rows.append(dict(i=int(j),deck=int(pairs[j][viewer]),opponent=int(pairs[j][1-viewer]),seed=seed*100003+int(j)+49*int(completed[j]),
                    seat=viewer,first_main_index=index,commands=n,handoffs=hand,turns=t,forced=sum(not s for s in legal[:-1]),
                    terminal_command_weight=.99**n,terminal_handoff_weight=.99**hand,terminal_turn_weight=.99**t,outcome=score))
            completed[j]+=1
            seats[j].clear();turns[j].clear();masks[j].clear();main[j].clear()
    assert np.all(completed==trials) and digest.hexdigest()==signature
    atomic_json(out,dict(behavior=behavior,games=49*trials,decisions=decisions,zero_reward_games=int(draws),first_main_opportunities=len(rows),
        summary=summaries(rows),by_own_deck={d:summaries([r for r in rows if r["deck"]==d]) for d in range(7)},
        trace_sha=sha(path),binding=sha(core_root()/"python/swb_core.pyd"),cases=rows,
        scope="At the first nonforced main decision of each observer with at least one non-end action, hold the entire remainder of the observed match fixed. Compute the coefficient on the final win/loss in the exact Monte Carlo return, with gamma=.99 per command, per actor handoff or per change of actual turn. Forced commands contribute to time. This does not equate a bootstrapped lambda-return with a Monte Carlo target and does not estimate the causal effect of retraining."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.data,a.out)
