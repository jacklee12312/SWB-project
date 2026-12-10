"""Paired normal matches against the observation-only reconstructed search opponent."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights, observation_width
from model import card_features
from natural_tactics import normal
from public_search import PublicSearch
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json


def run(learner,out,trials,seed):
    core=load_engine();root=core_root();torch.set_num_threads(2)
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes())
    bot=PublicSearch(core,bundle,decks)
    model=None
    if learner!="board":
        model,update=load_weights(Path(learner),card_features(bundle),"cpu")
    assignments=[(i,j,seed+trial*10007+i*97+j,seat)
                 for trial in range(trials) for i in range(7) for j in range(i,7) for seat in (0,1)]
    cases=[];counts=Counter()
    for begin in range(0,len(assignments),28):
        work=assignments[begin:begin+28]
        games=[normal(core,decks,i,j,s) for i,j,s,seat in work]
        rng=[np.random.default_rng(r[2]+9301) for r in work]
        ended=set();seen=[Counter() for _ in work]
        for step in range(1,2001):
            if len(ended)==len(work):
                break
            learned=[];chosen={};views={}
            for k,(i,j,s,seat) in enumerate(work):
                if k in ended:
                    continue
                g=games[k]
                obs=np.frombuffer(g.observation_v6(),np.uint8);views[k]=obs
                legal=g.legal_actions()
                if g.decision_player==seat:
                    if model:
                        learned.append(k)
                    else:
                        chosen[k]=board_move(obs,legal,rng[k])
                else:
                    audit=json.loads(g.player_information(g.decision_player))
                    action,method=bot.move(audit,obs,legal,rng[k])
                    # Prevent identical public decisions from cycling through fusion/cancel or pages.
                    public=(int(obs[0]),obs.tobytes(),tuple(legal))
                    if seen[k][public] and len(legal)>1:
                        choices=[a for a in legal if a!=action]
                        action=board_move(obs,choices,rng[k]);method="repeated_public_position"
                    seen[k][public]+=1
                    counts[method]+=1;chosen[k]=action
            if learned:
                data=np.stack([views[k][:observation_width(model)] for k in learned])
                masks=np.stack([np.frombuffer(games[k].mask(),np.uint8) for k in learned])
                with torch.inference_mode():
                    logits,_=model(torch.from_numpy(data))
                    moves=logits.masked_fill(~torch.from_numpy(masks).bool(),-torch.inf).argmax(1).tolist()
                chosen.update(zip(learned,moves))
            for k,action in chosen.items():
                g=games[k];assert g.mask()[action];g.step(action)
                if g.terminated or step==2000:
                    i,j,s,seat=work[k]
                    score=.5 if not g.terminated or g.winner not in (0,1) else float(g.winner==seat)
                    cases.append(dict(i=i,j=j,seed=s,seat=seat,steps=step,score=score,arena_cap=not g.terminated))
                    ended.add(k)
    assert len(cases)==len(assignments)
    scores={(r["i"],r["j"],r["seed"],r["seat"]):r["score"] for r in cases}
    strata=np.array([[np.mean([scores[i,j,seed+t*10007+i*97+j,seat] for seat in (0,1)])
                      for t in range(trials)] for i in range(7) for j in range(i,7)])
    gen=np.random.default_rng(70631);boot=[]
    if trials>1:
        for _ in range(2000):
            boot.append(np.take_along_axis(strata,gen.integers(trials,size=strata.shape),axis=1).mean())
    atomic_json(out,dict(agent=learner,checkpoint_sha=sha(Path(learner)) if model else None,
                         update=update if model else None,seed=seed,trials=trials,games=len(cases),
                         score=float(strata.mean()),paired_95=np.quantile(boot,[.025,.975]).tolist() if boot else None,
                         counts=dict(counts),wins=sum(r["score"]==1 for r in cases),draws=sum(r["score"]==.5 for r in cases),
                         losses=sum(r["score"]==0 for r in cases),arena_cap=sum(r["arena_cap"] for r in cases),
                         opponent_source=sha(Path(__file__).with_name("public_search.py")),cases=cases,
                         scope="Greedy tested policy versus a fixed approximate search agent. Search sees entitled POV only and reimports a simplified canonical position each main-phase move; pending choices and unsupported leader effects use the scripted board heuristic. Both seat assignments use the same seed."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--agent",default="board");p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=4);p.add_argument("--seed",type=int,default=9813401)
    a=p.parse_args();run(a.agent,a.out,a.trials,a.seed)
