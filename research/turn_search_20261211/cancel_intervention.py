"""A policy-only intervention after twice cancelling a fusion in the identical visible position."""
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch

from experiment import Player,make_row,opening,save_json
from runtime import core_root,load_engine
from turn_search import fallback,legal,observe

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-11T08:17:00+08:00").timestamp()
from fusion_retry import Memory

def run():
    torch.set_num_threads(1)
    core=load_engine();parent=Player(RAW/"parent.pt","cpu",False)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    diagnosis=json.loads((RAW/"capped-replay-diagnosis.json").read_bytes())
    states=[];memory=[];streams=[];records=[];not_found=[]
    for case in diagnosis["cases"]:
        g=opening(core,decks,case["a"],case["b"],case["seed"]);m=Memory()
        for j,a in enumerate(bytes.fromhex(case["actions"])):
            if a in m.blocked(core,g):break
            if a not in legal(g):raise ValueError("Logged command is illegal on engine replay")
            m.apply(core,g,a)
        else:not_found.append(case["seed"]);continue
        for rep in range(4):
            for arm in ("ordinary","guarded"):
                states.append(g.clone_game());memory.append(deepcopy(m))
                streams.append([np.random.default_rng(np.random.SeedSequence([case["seed"],rep,p,74569])) for p in (0,1)])
                records.append(dict(seed=case["seed"],verified=case["digest_matches"],arm=arm,repeat=rep,prefix_commands=j,
                                    acting_seat=g.decision_player,root_turn=g.turn,commands=0,guard_changes=0))
    cache={}
    for _ in range(2000):
        if time.time()>=END or (RAW/"stop-study").exists():raise TimeoutError("Local closeout")
        items=[];unknown={}
        for i,g in enumerate(states):
            if g.terminated or g.truncated:continue
            o=observe(g);moves=legal(g);key=(o.tobytes(),moves)
            items.append((i,g,moves,key))
            if key not in cache:unknown[key]=make_row(o,fallback(moves,"action"))
        if not items:break
        keys=list(unknown)
        for start in range(0,len(keys),64):
            part=keys[start:start+64]
            with torch.inference_mode():probs=parent.distributions([unknown[k] for k in part])[0].probs.numpy()
            for k,row in zip(part,probs):
                p=row[:len(k[1])].astype(np.float64);cache[k]=p/p.sum()
        for i,g,moves,key in items:
            r=records[i];u=streams[i][g.decision_player].random();p=cache[key]
            def choose(prob):
                return moves[min(len(moves)-1,int(np.searchsorted(prob.cumsum(),u,side="right")))]
            a=choose(p)
            if r["arm"]=="guarded":
                blocked=memory[i].blocked(core,g)
                if blocked:
                    pp=p*np.asarray([v not in blocked for v in moves],np.float64)
                    if pp.sum()>0:
                        adjusted=choose(pp/pp.sum());r["guard_changes"]+=adjusted!=a;a=adjusted
                memory[i].apply(core,g,a)
            else:g.step(a)
            r["commands"]+=1
    for r,g in zip(records,states):
        r.update(terminal=g.terminated,censored=not g.terminated,winner=g.winner if g.terminated else None,final_turn=g.turn)
    summary={}
    for arm in ("ordinary","guarded"):
        sel=[r for r in records if r["arm"]==arm]
        summary[arm]=dict(runs=len(sel),completed=sum(r["terminal"] for r in sel),
                          median_remaining_commands=float(np.median([r["commands"] for r in sel])),
                          median_turns_advanced=float(np.median([r["final_turn"]-r["root_turn"] for r in sel])))
    save_json(RAW/"cancel-intervention.json",dict(summary=summary,unqualified=not_found,records=records,
        scope="Selected first-update time limits only. Shared physical state and random draws per physical seat. Observed public view and legal mask must be restored twice."))
    print(summary,not_found)
if __name__=="__main__":run()

