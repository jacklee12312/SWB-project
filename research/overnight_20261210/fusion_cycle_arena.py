"""A matched intervention on immediate fusion/cancel revisits; both policies retain the entire legal set."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate import load_weights, observation_width
from fusion_cycle_policy import FusionCycleMemory
from model import card_features
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json


def estimates(rows,field):
    keys=sorted(set((r["i"],r["j"]) for r in rows))
    table={(r["i"],r["j"],r["seed"],r["seat"]):r[field] for r in rows}
    means=[]
    for i,j in keys:
        seeds=sorted({seed for a,b,seed,seat in table if (a,b)==(i,j)})
        means.append([(table[i,j,s,0]+table[i,j,s,1])/2 for s in seeds])
    matrix=np.array(means);rng=np.random.default_rng(173331)
    values=np.take_along_axis(np.broadcast_to(matrix,(3000,*matrix.shape)),rng.integers(matrix.shape[1],size=(3000,*matrix.shape)),axis=2).mean((1,2))
    return dict(mean=float(matrix.mean()),paired_95=np.quantile(values,[.025,.975]).tolist())


def run(checkpoint,out,repeats,seed,archive,batch=32):
    torch.set_num_threads(2);root=core_root();core=load_engine()
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    net,_=load_weights(checkpoint,printed,"cpu")
    jobs=[(i,j,seed+t*10007+i*97+j,seat) for t in range(repeats) for i in range(7) for j in range(i,7) for seat in (0,1)]
    start=time.monotonic();cases=[];coverage=Counter()
    for offset in range(0,len(jobs),batch):
        twin=[r for r in jobs[offset:offset+batch] for _ in range(2)]
        games=[normal(core,decks,i,j,s) for i,j,s,_ in twin]
        rng=[np.random.default_rng(s+9301) for i,j,s,seat in twin]
        mem=[FusionCycleMemory() for _ in twin];cnt=[Counter() for _ in twin]
        active=set(range(len(twin)));cache={};done={}
        for step in range(1,2001):
            if not active:break
            data={};needed={}
            for i in sorted(active):
                game=games[i];whose=game.decision_player
                view=game.observation_v6();mask=game.mask();legal=game.legal_actions()
                obs=np.frombuffer(view,np.uint8)
                data[i]=(view,mask,legal,whose)
                if whose==twin[i][3]:
                    key=view[:observation_width(net)]
                    if key not in cache:needed[key]=None
            if needed:
                keys=list(needed)
                with torch.inference_mode():
                    logits,_=net(torch.from_numpy(np.stack([np.frombuffer(k,np.uint8) for k in keys])))
                cache.update(zip(keys,logits.numpy()))
            for i in sorted(active):
                g=games[i];view,mask,legal,actor=data[i]
                if actor==twin[i][3]:
                    vals=cache[view[:observation_width(net)]]
                    raw=max(legal,key=vals.__getitem__)
                    blocked=mem[i].considered(view,mask)
                    pick=raw
                    if raw in blocked:
                        cnt[i]["would_repeat_confirmed_begin"]+=1
                        if i%2:
                            remaining=[a for a in legal if a not in blocked]
                            if remaining:
                                pick=max(remaining,key=vals.__getitem__);cnt[i]["replacements"]+=1
                    desc=json.loads(core.describe_action(g,pick))
                    mem[i].observe_own_move(view,mask,pick,desc)
                    cnt[i]["agent_decisions"]+=1
                    if desc["type"]=="begin_fusion":cnt[i]["begin"]+=1
                    if (desc.get("option") or {}).get("option_id")=="fusion:cancel":cnt[i]["cancel"]+=1
                else:pick=board_move(np.frombuffer(view,np.uint8),legal,rng[i])
                assert mask[pick]
                reward,terminal,cut=g.step(pick)
                if terminal or cut:
                    score=.5 if reward==0 else float((reward>0)==(actor==twin[i][3]))
                    done[i]=(score,step,int(cut));active.remove(i)
        assert not active
        for j,(i,k,s,seat) in enumerate(twin[::2]):
            a,b=j*2,j*2+1
            if not cnt[b]["replacements"]:
                assert done[a]==done[b] and cnt[a]==cnt[b]
            r=dict(i=i,j=k,seed=s,seat=seat,raw_score=done[a][0],guarded_score=done[b][0],delta=done[b][0]-done[a][0],
                raw_commands=done[a][1],guarded_commands=done[b][1],raw_cut=done[a][2],guarded_cut=done[b][2],
                raw_activity=dict(cnt[a]),guarded_activity=dict(cnt[b]))
            cases.append(r)
        print("completed",len(cases),"of",len(jobs),"paired games",flush=True)
    totals={}
    for mode in ("raw","guarded"):
        activity=Counter()
        for r in cases:activity.update(r[mode+"_activity"])
        totals[mode]=dict(commands=sum(r[mode+"_commands"] for r in cases),truncations=sum(r[mode+"_cut"] for r in cases),
            active=dict(activity),score=estimates(cases,mode+"_score"))
    matched=None
    if archive:
        old=json.loads(archive.read_bytes())
        assert old["checkpoint_sha256"]==sha(checkpoint) and old["seed"]==seed and old["games"]==len(cases)
        mapped={(r["deck_a"],r["deck_b"],r["seed"],r["agent_seat"]):(r["steps"],r["score"]) for r in old["cases"]}
        matched=sum(mapped[r["i"],r["j"],r["seed"],r["seat"]]==(r["raw_commands"],r["raw_score"]) for r in cases)
    atomic_json(out,dict(pairs=len(cases),intervened_games=sum(bool(r["guarded_activity"].get("replacements")) for r in cases),
        delta=estimates(cases,"delta"),totals=totals,cases=cases,prior_matches_reproduced=matched,
        seconds=time.monotonic()-start,binding=sha(root/"python/swb_core.pyd"),checkpoint_sha=sha(checkpoint),
        scope="Same greedy Small model and fixed board opponent in each twin. After beginning a fusion and immediately choosing fusion:cancel, the policy suppresses that same begin only if all 2,988 actor bytes and the true 112-byte legal mask return exactly to the root. It keeps all other legal choices and prefers the next highest logit. The environment, rewards, state, raw legal masks and training weights are identical across arms. Opponent tie RNG is held fixed; matched seats share chance seeds within deck pair."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("checkpoint","out"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--archive",type=Path);p.add_argument("--repeats",type=int,default=4);p.add_argument("--seed",type=int,default=9922313)
    p.add_argument("--batch",type=int,default=32)
    a=p.parse_args();run(a.checkpoint,a.out,a.repeats,a.seed,a.archive,a.batch)
