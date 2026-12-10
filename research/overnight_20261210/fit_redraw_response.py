"""Fit equal-data early-play readouts, then execute their choices against archived physical outcomes."""
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
LAMBDAS=(.3,3.,30.,300.)


def load_bank(split,model,projection,vocab):
    part=RAW/f"redraw-response-{split}.npz";raw=json.loads(part.with_suffix(".json").read_bytes())
    assert sha(part)==raw["observations"]
    with np.load(part) as d:obs=d["obs"];seeds=d["seed"]
    rows=raw["rows"];assert [r["seed"] for r in rows]==seeds.tolist()
    all_x=[];all_logits=[];outcomes=[];counts=[];parts=[]
    captured=[]
    hook=model.score[-1].register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach()))
    try:
        for start in range(0,len(rows),48):
            b=obs[start:start+48]
            with torch.inference_mode():logit,_=model(torch.from_numpy(b[:,:observation_width(model)].copy()))
            encoded=torch.nn.functional.layer_norm(captured.pop(),(model.score[-1].in_features,))
            feats=(encoded@projection).cpu().numpy();logit=logit.cpu().numpy()
            for j,row in enumerate(rows[start:start+len(b)]):
                a=np.array(row["actions"]);ss=b[j,32:104].reshape(9,8)[a-1].astype(int)
                identity=ss[:,0]+256*ss[:,1]
                onehot=np.zeros((len(a),len(vocab)+1))
                for k,idx in enumerate(identity):onehot[k,vocab.get(idx,len(vocab))]=1
                x=np.column_stack([feats[j,a],logit[j,a],onehot,ss[:,2:]/12])
                all_x.append(x-x.mean(0));all_logits.append(logit[j,a])
                outcomes.append(np.array(row["scores"]));counts.append(row["reported_count"]);parts.append(len(a))
    finally:hook.remove()
    return dict(raw=raw,rows=rows,x=np.concatenate(all_x),ys=outcomes,count=np.repeat(counts,parts),parts=np.array(parts),
                logits=all_logits,sha=sha(part))


def features(bank,scale,visible):
    x=bank["x"]/scale
    if not visible:return x
    count=np.eye(5)[bank["count"]]-.2
    return np.column_stack([x,(x[:,None,:]*count[:,:,None]).reshape(len(x),-1)])


def pick(bank,scores):
    splits=np.cumsum(bank["parts"])[:-1]
    by_root=np.split(scores,splits)
    arg=np.array([int(x.argmax()) for x in by_root])
    vals=np.array([y[a] for y,a in zip(bank["ys"],arg)])
    return arg,vals


def bootstrap(rows,delta,total_rolls=32):
    # Include all scheduled starts even if only one seat reached this decision.
    loc=defaultdict(lambda:np.zeros(2))
    for row,z in zip(rows,delta):
        entry=loc[(row["own"],row["enemy"],row["seed"])];entry[0]+=z;entry[1]+=1
    arrays=[]
    for i in range(7):
        for j in range(7):
            arr=[v for (a,b,_),v in sorted(loc.items()) if (a,b)==(i,j)]
            assert len(arr)<=total_rolls
            arrays.append(arr+[np.zeros(2) for _ in range(total_rolls-len(arr))])
    totals=np.array(arrays);rs=np.random.default_rng(884363)
    draws=rs.integers(0,total_rolls,(5000,49,total_rolls))
    samples=totals[np.arange(49)[None,:,None],draws].sum((1,2))
    return np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()


def run():
    for _ in range(160):
        if all((RAW/f"redraw-response-{s}.json").is_file() for s in ("train","development","heldout")):break
        time.sleep(20)
    torch.set_num_threads(2)
    root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes());ds=json.loads((root/"data/decks/fixtures.json").read_bytes())
    by={c["card_id"]:i+1 for i,c in enumerate(bundle["cards"])}
    vocab={k:i for i,k in enumerate(sorted({by[x] for d in ds for x in d["card_ids"]}))}
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");model,_=load_weights(ref,card_features(bundle),"cpu")
    p=np.random.default_rng(449733).normal(size=(model.score[-1].in_features,64));p,_=np.linalg.qr(p)
    projection=torch.from_numpy(p.astype(np.float32))
    d,v,t=[load_bank(s,model,projection,vocab) for s in ("train","development","heldout")]
    assert len({q["raw"]["binding"] for q in (d,v,t)})==1
    assert set(r["seed"] for r in d["rows"]).isdisjoint(r["seed"] for r in t["rows"])
    scale=np.maximum(np.sqrt((d["x"]**2).mean(0)),.15)
    y=np.concatenate([row-row.mean() for row in d["ys"]]);weight=1/np.repeat(d["parts"],d["parts"])
    results={};fitted={};decisions={};sc={}
    for mode in ("masked","visible"):
        x=features(d,scale,mode=="visible");xv=features(v,scale,mode=="visible");xt=features(t,scale,mode=="visible")
        covariance=x.T@(weight[:,None]*x);rhs=x.T@(weight*y)
        eigen,basis=np.linalg.eigh(covariance);projected=basis.T@rhs
        ranking={};all_w={}
        for reg in LAMBDAS:
            w=basis@(projected/(np.maximum(eigen,0)+reg));all_w[reg]=w
            ranking[reg]=float(pick(v,xv@w)[1].mean())
        reg=max(LAMBDAS,key=lambda k:(ranking[k],k));w=all_w[reg]
        decisions[mode],sc[mode]=pick(t,xt@w)
        fitted[mode]=w;results[mode]=dict(reg=reg,parameters=len(w),development_scores=ranking,terminal_score=float(sc[mode].mean()))
    ids,base=pick(t,np.concatenate(t["logits"]));decisions["frozen"]=ids;sc["frozen"]=base
    rows=t["rows"];delta=sc["visible"]-sc["masked"];unique=sum(max(y)>min(y) for y in t["ys"])
    for mode in ("masked","visible"):
        diff=sc[mode]-base;results[mode].update(versus_frozen=float(diff.mean()),versus_frozen_95=bootstrap(rows,diff))
    trials=[]
    for k,row in enumerate(rows):
        trials.append({j:row[j] for j in ("seed","own","enemy","viewer","first","turn","reported_count")}|{
            "action":{m:row["actions"][decisions[m][k]] for m in decisions},
            "score":{m:float(sc[m][k]) for m in sc}})
    np.savez_compressed(RAW/"redraw-response-readouts.npz",scale=scale,projection=projection.numpy(),vocab=np.array(sorted(vocab)),**fitted)
    atomic_json(RAW/"redraw-response-results.json",dict(binding=t["raw"]["binding"],parent=sha(ref),splits={s:q["raw"]["counts"] for s,q in
        zip(("train","development","heldout"),(d,v,t))},readouts=results,frozen_score=float(base.mean()),oracle_upper=float(np.mean([max(y) for y in t["ys"]])),
        delta=float(delta.mean()),paired_95=bootstrap(rows,delta),openings_denominator=int(t["raw"]["counts"]["openings"]),
        difference_per_scheduled_opening=float(delta.sum()/t["raw"]["counts"]["openings"]),different_actions=int(sum(decisions["masked"]!=decisions["visible"])),
        changed_reward=int(sum(delta!=0)),different_branch_returns=int(unique),wins_gained=int(sum(delta>0)),wins_lost=int(sum(delta<0)),cases=trials,
        design="raw/redraw-response-design.json",bank_sha=[q["sha"] for q in (d,v,t)],
        scope="First ordinary play among distinct card identities; every compared alternative rolled out to a real terminal under the registered scripted continuations. Each data split has distinct chance seeds. Public counts are provided only after both confirmed; identities and private swap locations never enter either readout. Interval conditional on this trained pair and the specified opponent."))


if __name__=="__main__":run()
