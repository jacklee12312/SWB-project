"""Reach pairs of indistinguishable normal early positions with different public redraw counts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import numpy as np

from redraw_response_bank import root,terminal
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def all_options(core,g):
    return [(a,core.describe_action(g,a)) for a in g.legal_actions()]


def setup(core,profiles,viewer,seed,cheap):
    history=[]
    r=root(core,profiles,viewer,seed,cheap,history)
    if isinstance(r,str):return None
    g,acts,count,first=r
    return g,acts,count,history,first


def payoffs(worlds,acts,viewer,domain,n):
    data=np.empty((n,2,len(acts)));commands=truncations=0
    for i in range(n):
        tape=domain+i*9973
        for k,g in enumerate(worlds):
            branch=g.diagnostic_future_chance_clone(tape)
            for j,a in enumerate(acts):
                y,t,cut=terminal(branch,viewer,tape+59131,a)
                data[i,k,j]=y;commands+=t;truncations+=cut
    return data,commands,truncations


def make_plan(q):
    known=q.mean(0).argmax(1);blind=np.repeat(q.mean((0,1)).argmax(),2)
    return known,blind


def run():
    core=load_engine();d=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    b=json.loads((core_root()/"data/bundle.json").read_bytes());cheap={c["card_id"] for c in b["cards"] if c["card_type"]=="随从" and c["cost"]<=2}
    bank=json.loads((RAW/"redraw-response-heldout.json").read_bytes());pool=[(i,r) for i,r in enumerate(bank["rows"]) if max(r["scores"])>min(r["scores"])][:128]
    with np.load(RAW/"redraw-response-heldout.npz") as d0:packed=d0["obs"]
    admitted=[];counts=Counter();searched=[];source_sha=sha(core.__file__)
    for ix,row in pool:
        seed=row["seed"];viewer=row["viewer"];owner=1-viewer
        ds=[d[row["own"]],d[row["enemy"]]]
        if viewer:ds.reverse()
        original=setup(core,ds,viewer,seed,cheap);g,aa,r0,history,first=original
        assert aa==row["actions"] and g.observation_v8(viewer)==packed[ix].tobytes() and r0==row["reported_count"]
        left=np.array([terminal(g,viewer,seed,a)[0] for a in aa]);assert left.tolist()==row["scores"]
        had=set(np.flatnonzero(left==left.max()));descs=all_options(core,g)
        ids=ds[owner]["card_ids"];swaps=[(i,j) for i in range(40) for j in range(i+1,40) if ids[i]!=ids[j]]
        random.Random(seed+67*viewer+401491).shuffle(swaps);rc=Counter();found=None
        for i,j in swaps[:80]:
            rc["proposed"]+=1
            cards=ids.copy();cards[i],cards[j]=cards[j],cards[i];ds2=ds.copy();ds2[owner]=dict(ds[owner],card_ids=cards)
            other=setup(core,ds2,viewer,seed,cheap)
            if other is None:continue
            w,acts,r1,tr,first2=other
            if history!=tr or aa!=acts or first2!=first or all_options(core,w)!=descs:continue
            rc["same_old_information"]+=1
            if r0==r1:continue
            rc["different_redraw_count"]+=1
            right=np.array([terminal(w,viewer,seed,a)[0] for a in aa])
            best=set(np.flatnonzero(right==right.max()))
            if not had.isdisjoint(best):continue
            rc["disjoint_best_in_original_continuation"]+=1
            found=dict(seed=seed,viewer=viewer,own=row["own"],enemy=row["enemy"],swap=[i,j],counts=[r0,r1],actions=aa,
                       discovery=[left.tolist(),right.tolist()],matched_boundaries=len(tr),action_meanings=descs,
                       old_root_sha=hashlib.sha256(g.observation_v8(viewer)).hexdigest(),original_index=ix)
            if len(admitted)<6:admitted.append((found,[g,w]))
            break
        counts.update(rc);searched.append(dict(index=ix,seed=seed,stats=dict(rc),found=found is not None))
        if len(searched)%16==0:print("searched",len(searched),"admitted",len(admitted),dict(counts),flush=True)
    all_results=[]
    for ir,(row,worlds) in enumerate(admitted):
        acts=row["actions"];viewer=row["viewer"]
        train,t1,c1=payoffs(worlds,acts,viewer,69216531+ir*1900001,32)
        test,t2,c2=payoffs(worlds,acts,viewer,89216531+ir*1900001,128)
        known,blind=make_plan(train)
        choose=lambda z,plan:z[:,np.arange(2),plan].mean(1)
        with_count=choose(test,known);without=choose(test,blind);delta=with_count-without
        idx=np.random.default_rng(18117).integers(0,128,(5000,128))
        result=dict(**row,fit_q=train.mean(0).tolist(),test_q=test.mean(0).tolist(),public_plan=[acts[i] for i in known],
                    blind_plan=[acts[i] for i in blind],test_with=float(with_count.mean()),test_without=float(without.mean()),delta=float(delta.mean()),
                    paired_chance_95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),held_tape_differences=delta.tolist(),
                    fit_terminals=int(train.size),held_terminals=int(test.size),commands=t1+t2,truncations=c1+c2)
        all_results.append(result);print("confirmed",ir+1,result["delta"],result["paired_chance_95"],flush=True)
        atomic_json(RAW/"redraw-information-game-progress.json",dict(cases=all_results,search_counts=dict(counts)))
    atomic_json(RAW/"redraw-information-game.json",dict(binding=source_sha,heldout_bank=bank["observations"],screened=len(pool),counts=dict(counts),
        roots_found=sum(r["found"] for r in searched),confirmed=len(all_results),tested_cases=all_results,screening=searched,
        scope="Matched old full observation histories in ordinary games with a count-informative scripted opponent. Equal mass on the two selected hidden worlds, fixed legal first play and fixed board-policy continuation after it. Engine chance and policy tie-breaking are freshly sampled after the root; same chance flows across worlds and actions. Selected examples cannot estimate population prevalence.",
        design="raw/redraw-information-game-design.json"))


if __name__=="__main__":run()
