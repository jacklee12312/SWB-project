"""Sample independent complete games from the frozen Small policy on the accepted v7 rules."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from model import card_features
from natural_tactics import normal
from recipe_exposure import Run
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run(weights,out):
    root=core_root();engine=load_engine();torch.set_num_threads(2)
    printed=json.loads((root/"data/bundle.json").read_bytes());ids=np.array([0]+[c["card_id"] for c in printed["cards"]])
    policy,_=load_weights(weights,card_features(printed),"cpu");width=observation_width(policy)
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());rec=Run(weights.stem,ids)
    seeds=[(i,j,31471*100003+i*7+j+49*k) for k in range(8) for i in range(7) for j in range(7)]
    games=[normal(engine,decks,i,j,s) for i,j,s in seeds]
    rng=[np.random.default_rng(np.random.SeedSequence([s,724041])) for i,j,s in seeds]
    active=list(range(len(games)));traces=[[] for _ in games];results=[None]*len(games)
    for t in range(2000):
        nxt=[]
        for off in range(0,len(active),48):
            group=active[off:off+48]
            obs=np.stack([np.frombuffer(games[i].observation_v7(),np.uint8) for i in group])
            mask=np.stack([np.frombuffer(games[i].mask(),np.uint8) for i in group])
            with torch.inference_mode():
                logits,_=policy(torch.from_numpy(obs[:,:width]))
                p=torch.softmax(logits.masked_fill(~torch.from_numpy(mask).bool(),-torch.inf),-1).double().numpy()
            for j,i in enumerate(group):
                # Each opportunity has its own uniform stream, independent of when other games finish.
                cdf=p[j].cumsum();move=int(np.searchsorted(cdf,rng[i].random()*cdf[-1],side="right"))
                g=games[i];assert mask[j,move];rec.add(obs[j],move,i);traces[i].append(move)
                actor=g.decision_player;r,done,cut=g.step(move)
                if done or cut:
                    results[i]=dict(own=seeds[i][0],opp=seeds[i][1],seed=seeds[i][2],score=.5 if r==0 else float((r>0)==(actor==0)),
                        truncated=bool(cut),actions=traces[i])
                else:nxt.append(i)
        active=nxt
        if not active:break
        if (t+1)%200==0:print(t+1,"ticks",len(active),"unfinished",flush=True)
    assert all(r is not None for r in results) and len(results)==392
    atomic_json(out,dict(summary=rec.result(len(games),weights),binding=sha(engine.__file__),weights=sha(weights),opportunity_digest=sha(root/"data/decks/fixtures.json"),
        games=results,scope="Greedy-free frozen Small self-play on v7, CPU fp32, independent per-game uniforms, 8 complete games in every ordered matchup. No copied action is forced after a rule change. Same opportunities and uniforms for both model ages; policy outcomes may diverge."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--weights",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.weights,a.out)
