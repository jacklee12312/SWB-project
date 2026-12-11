"""Intervene for one turn from the same hidden physical game, then restore a common continuation."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch
from experiment import Player,make_row,opening,save_json
from runtime import core_root,load_engine
from scripted import board_move
from turn_search import fallback,generate,legal,observe,signature

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
OUT=RAW/"state-turn-intervention.json"
END=datetime.fromisoformat("2026-12-11T08:17:00+08:00").timestamp()
ARMS=("A","B_actor","B_search")
SEEDS=(3101,3701)

def roots_for(core,decks,index):
    a,b=divmod(index,len(decks));seed=1000100000+index
    g=opening(core,decks,a,b,seed);rng=np.random.default_rng(seed+17)
    used=set();out=[]
    for _ in range(300):
        if g.terminated or g.truncated:break
        o=observe(g);moves=legal(g);turn=g.turn
        band="early" if 2<=turn<6 else "middle" if 6<=turn<11 else "late" if turn>=11 else ""
        if band and band not in used and o[1]==1 and len(moves)>1:
            out.append((dict(game=index,deck_a=a,deck_b=b,seed=seed,turn=turn,seat=g.decision_player,stage=band,
                             observation_hash=hashlib.sha256(o.tobytes()+g.mask()).hexdigest()),g.clone_game()))
            used.add(band)
        if len(used)==3:break
        g.step(board_move(o,moves,rng))
    return out

def turns(core, roots, actor, search):
    gs=[g.clone_game() for _,g in roots]
    paths=[[] for _ in gs];queues=[[] for _ in gs];prior=[None]*len(gs)
    for _ in range(64):
        active=[i for i,g in enumerate(gs) if not(g.terminated or g.truncated) and
                (g.turn,g.decision_player)==(roots[i][0]["turn"],roots[i][0]["seat"])]
        if not active:break
        rows=[];choices=[];ids=[]
        for i in active:
            g=gs[i];o=observe(g);m=legal(g)
            if queues[i]:
                mark,a=queues[i][0]
                if a in m and signature(o,m,prior[i])==mark:
                    queues[i].pop(0);prior[i]=o;g.step(a);paths[i].append(a);continue
                queues[i].clear()
            plans=generate(core,g,o,m,Counter(),finish_pruned=False) if search else fallback(m,"action")
            rows.append(make_row(o,plans));choices.append(plans);ids.append(i)
        if rows:
            with torch.inference_mode(): picks=actor.distributions(rows)[0].logits.argmax(1).tolist()
            for i,row,plans,p in zip(ids,rows,choices,picks):
                plan=plans[p];a=plan.actions[0];queues[i]=list(zip(plan.expected,plan.actions[1:]))
                prior[i]=row.obs;gs[i].step(a);paths[i].append(a)
    return list(zip(gs,paths))

def finish(branches,parent):
    states=[];streams=[];ids=[];scores={}
    for key,(g,meta,cut) in branches.items():
        scores[key]=[]
        for rep in range(4):
            if cut or g.terminated or g.truncated:
                val=float(g.winner==meta["seat"]) if g.terminated and g.winner in (0,1) else .5
                scores[key].append((val,cut or not g.terminated));continue
            states.append(g.clone_game());ids.append((key,rep))
            streams.append([np.random.default_rng(np.random.SeedSequence([meta["seed"],meta["turn"],rep,p,63521])) for p in (0,1)])
    for _ in range(400):
        if time.time()>=END:raise TimeoutError("Local study closeout")
        active=[i for i,g in enumerate(states) if not(g.terminated or g.truncated)]
        if not active:break
        for start in range(0,len(active),64):
            chunk=active[start:start+64]
            obs=np.stack([observe(states[i]) for i in chunk])
            masks=np.stack([np.frombuffer(states[i].mask(),np.uint8) for i in chunk])
            with torch.inference_mode():
                logits,_=parent.net(torch.from_numpy(obs))
                probs=logits.masked_fill(~torch.from_numpy(masks).bool(),-1e9).softmax(1).numpy()
            for i,probs_i in zip(chunk,probs):
                g=states[i];pr=probs_i.astype(np.float64)
                g.step(int(streams[i][g.decision_player].choice(112,p=pr/pr.sum())))
    for (key,rep),g in zip(ids,states):
        seat=branches[key][1]["seat"]
        val=float(g.winner==seat) if g.terminated and g.winner in (0,1) else .5
        scores[key].append((val,not g.terminated))
    return scores

def summarize(rows):
    out={}
    for arm in ARMS[1:]:
        game_diffs=defaultdict(list);seed_diffs=defaultdict(list)
        changes=0
        for r in rows:
            d=np.mean(r[arm]["scores"])-np.mean(r["A"]["scores"])
            game_diffs[r["game"]].append(d);seed_diffs[r["model_seed"]].append(d)
            changes+=r[arm]["path"]!=r["A"]["path"]
        if not game_diffs:continue
        x=np.array([np.mean(v) for v in game_diffs.values()])
        rng=np.random.default_rng(51481)
        boot=rng.choice(x,size=(10000,len(x))).mean(1)
        lo,hi=np.percentile(boot,[2.5,97.5])
        out[arm]=dict(delta=float(x.mean()),lo95=float(lo),hi95=float(hi),path_changes=changes,
                      seed_means={k:float(np.mean(v)) for k,v in seed_diffs.items()},source_games=len(x))
    return out

def run():
    torch.set_num_threads(1)
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    models={}
    for seed in SEEDS:
        for arm in ("action","no_forced_end"):
            cp=next(RAW.glob(f"swb-research-*/results/s{seed}-{arm}/weights-0048.pt"))
            models[seed,arm]=Player(cp,"cpu",False)
    parent=Player(RAW/"parent.pt","cpu",False)
    old=json.loads(OUT.read_bytes()) if OUT.exists() else {}
    rows=old.get("rows",[]);unique=old.get("unique_continuations",0)
    for start in range(old.get("processed_games",0),49,7):
        if time.time()>=END or (RAW/"stop-study").exists():break
        roots=[r for i in range(start,min(start+7,49)) for r in roots_for(core,decks,i)]
        branches={};lookup={}
        for seed in SEEDS:
            for arm in ARMS:
                model=models[seed,"action" if arm=="A" else "no_forced_end"]
                for i,(g,path) in enumerate(turns(core,roots,model,arm=="B_search")):
                    meta=roots[i][0];key=(i,tuple(path))
                    cut=not(g.terminated or g.truncated) and (g.turn,g.decision_player)==(meta["turn"],meta["seat"])
                    if key in branches and branches[key][0].fingerprint()!=g.fingerprint():
                        raise AssertionError("Identical command path reached a different engine state")
                    branches[key]=(g,meta,cut);lookup[seed,arm,i]=key
        scores=finish(branches,parent);unique+=4*len(branches)
        for i,(meta,_) in enumerate(roots):
            for seed in SEEDS:
                record=dict(**meta,model_seed=seed)
                for arm in ARMS:
                    key=lookup[seed,arm,i];values=scores[key]
                    if len(values)!=4:raise AssertionError("Continuation pairing failed")
                    record[arm]=dict(path=list(key[1]),scores=[v for v,c in values],cuts=sum(c for v,c in values),
                                     capped_turn=branches[key][2])
                rows.append(record)
        save_json(OUT,dict(rows=rows,summary=summarize(rows),processed_games=min(start+7,49),unique_continuations=unique,
                           complete=start+7>=49,limit_current_turn=64,limit_future_commands=400,repeats=4))
        print(min(start+7,49),"source games",len(rows),"paired state/seed comparisons",flush=True)

if __name__=="__main__":run()

