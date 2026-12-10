"""Out-of-list hand forecasting with equal numbers of pure and mixed training games."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from archetype_belief import complete,empirical_loss,paired_ci
from archetype_shift import features
from runtime import sha
from train import atomic_json


def load(path):
    with np.load(path) as data:return {k:data[k] for k in data}


def regression(x,y,known=None):
    mean=x.mean(0);scale=x.std(0).clip(.1,None)
    design=torch.tensor((x-mean)/scale,dtype=torch.float64)
    multiple=known is None
    size=int(y.max())+1 if multiple else y.shape[1]
    w=torch.zeros(x.shape[1],size,dtype=torch.float64,requires_grad=True)
    b=torch.zeros(size,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=80,line_search_fn="strong_wolfe")
    Y=torch.tensor(y,dtype=torch.long if multiple else torch.float64)
    keep=None if multiple else torch.tensor(known==0)
    def closure():
        opt.zero_grad();score=design@w+b
        if multiple:
            loss=F.cross_entropy(score,Y)+.005*w.square().sum()
        else:
            err=F.binary_cross_entropy_with_logits(score,Y,reduction="none")
            loss=(err*keep).sum()/keep.sum()+.005*w.square().sum()/size
        loss.backward();return loss
    opt.step(closure)
    def transform(xx):
        with torch.no_grad():
            t=torch.tensor((xx-mean)/scale,dtype=torch.float64)@w+b
            return (t.softmax(1) if multiple else t.sigmoid()).numpy()
    return transform


def fit(train,sel,num_classes):
    x=features(train)[sel];y=train["hand"][sel].astype(float);known=train["known"][sel]
    labels=train["deck"][sel];turn=train["stage"][sel];bucket=(train["nums"][sel,3].astype(int)//2).clip(0,4)
    direct=regression(x,y,known);gate=regression(x,labels)
    rates=np.zeros((num_classes,5,5,y.shape[1]))
    for k in range(num_classes):
        worlds=labels==k
        def rate(where,prior,mass):
            allowed=(known[where]==0)
            return ((allowed*y[where]).sum(0)+mass*prior)/(allowed.sum(0)+mass)
        base=rate(worlds,.5,1)
        for t in range(5):
            stage=worlds&(turn==t);by_turn=rate(stage,base,10)
            for s in range(5):rates[k,t,s]=rate(stage&(bucket==s),by_turn,8)
    def predict(test):
        xx=features(test);pp=gate(xx);st=test["stage"];hh=(test["nums"][:,3].astype(int)//2).clip(0,4)
        cards=rates[:,st,hh].transpose(1,0,2)
        return dict(direct=direct(xx),prior=cards.mean(1),posterior=(cards*pp[:,:,None]).sum(1))
    return predict


def outcomes(test,forecasts):
    result={}
    p0=forecasts["pure_posterior"];y=test["hand"].astype(float);known=test["known"]
    nmax=int(test["deck"].max())
    categories={"pure_endpoints":(test["deck"]==0)|(test["deck"]==nmax),
                "unseen_hybrid_ratios":(test["deck"]!=0)&(test["deck"]!=nmax)}
    categories.update({"ratio_"+str(k):(test["deck"]==k) for k in range(nmax+1)})
    for label,rows in categories.items():
        keep=rows[:,None]&(known==0);truth=y[keep];groups=np.broadcast_to(test["group"][:,None],keep.shape)[keep]
        scores={}
        for name,p in forecasts.items():
            loss=empirical_loss(p[keep],truth);change=loss-empirical_loss(p0[keep],truth)
            scores[name]=dict(log_loss=float(loss.mean()),brier=float(np.mean((p[keep]-truth)**2)),
                              delta_vs_pure_posterior=float(change.mean()),delta_95=paired_ci(change,groups))
        result[label]=dict(n_rows=int(rows.sum()),n_unconfirmed_labels=int(keep.sum()),scores=scores)
    return result


def run(out):
    raw=out.parent;torch.set_num_threads(2);stats={};evaluations={}
    files={}
    for mode in ("uniform","board"):
        paths=[raw/f"archetype-{mode}.npz",raw/f"archetype-shift-{mode}.npz",raw/f"archetype-novel-{mode}.npz"]
        pure,mixed,held=[load(p) for p in paths]
        assert np.array_equal(pure["signature_ids"],held["signature_ids"]) and np.array_equal(mixed["signature_ids"],held["signature_ids"])
        assert not set(mixed["fraction_b"][1:-1]).intersection(held["fraction_b"][1:-1])
        pure_select=(pure["roll"]%4!=3)&(pure["stage"]>0)&complete(pure)
        mixed_select=(mixed["group"]//14<12)&(mixed["stage"]>0)
        stats[mode]=dict(pure_games_scheduled=840,mixed_games_scheduled=840,
            pure_training_rows=int(pure_select.sum()),mixed_training_rows=int(mixed_select.sum()),
            new_test_games=int(held["matched_openings"])*len(held["fraction_b"]),test_rows=len(held["stage"]),
            training_fraction=mixed["fraction_b"].tolist(),test_fraction=held["fraction_b"].tolist(),
            files=[dict(path=p.name,sha=sha(p)) for p in paths])
        files[mode]=(fit(pure,pure_select,2),fit(mixed,mixed_select,5),held)
    for train,(p,m,_) in files.items():
        for test,(_,_,ds) in files.items():
            pred={f"{tag}_{name}":arr for tag,model in (("pure",p),("mixed",m)) for name,arr in model(ds).items()}
            evaluations[train+"_to_"+test]=outcomes(ds,pred)
    atomic_json(out,dict(data=stats,evaluations=evaluations,scope="Offline multi-label hand heads and gated mixtures, each trained on exactly 840 scheduled normal games per behavior. Public state and observed card-play counts only; supervised target is capped presence of 15 signature identities not already confirmed in hand. Held-out interior deck compositions use four new ratios and fresh seeds. Disjoint copy counts prevent overlap of training and testing hybrid deck lists. Reported intervals resample chance groups within observer deck and seat. A proper hand-prediction improvement need not improve interactive policy strength."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
