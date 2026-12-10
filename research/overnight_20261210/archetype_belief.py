"""Out-of-seed public archetype probabilities and their predictive value for uncertain hands."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from train import atomic_json


def empirical_loss(p,y):
    p=np.clip(p,1e-7,1.-1e-7)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def metrics(p,y):
    bins=np.minimum((10*p).astype(int),9)
    ece=sum(np.abs((p[bins==j]-y[bins==j]).sum()) for j in range(10))/len(y)
    return dict(n=len(y),log_loss=float(empirical_loss(p,y).mean()),brier=float(np.mean((p-y)**2)),
                accuracy=float(np.mean((p>=.5)==y)),calibration_error_10_bins=float(ece))


def shared_features(x,model,ids_of_index):
    o=x["obs"];sig=x["signature_ids"].tolist()
    index={k:i for i,k in enumerate(sig)}
    h=o[:,1408:1696].reshape(-1,24,12)
    count=np.zeros((len(o),len(sig)))
    for k in range(len(o)):
        for row in h[k]:
            if row[0]==4 and row[1]==1:
                ix=int(row[4])+256*int(row[5]);cid=ids_of_index[ix] if ix<len(ids_of_index) else None
                if cid in index:count[k,index[cid]]+=1
    current=np.column_stack([x["board"],x["known"],x["grave"],x["nums"][:,[0,1,2,3,4,5,6,8]]])
    store=[]
    def collect_global(module,args,result):store.append(result[:,0].detach().cpu().numpy().copy())
    hook=model.output_norm.register_forward_hook(collect_global)
    try:
        with torch.inference_mode():
            for start in range(0,len(o),64):
                model(torch.from_numpy(o[start:start+64,:observation_width(model)]))
    finally:hook.remove()
    return dict(current=current,recent24=np.column_stack([current,count]),all_public_plays=np.column_stack([current,x["played"]]),
                frozen_small=np.concatenate(store))


def fit(x,y):
    mu=x.mean(0);sd=x.std(0).clip(.1,None)
    design=torch.from_numpy(np.asarray((x-mu)/sd,np.float64))
    labels=torch.tensor(y,dtype=torch.float64)
    weights=torch.zeros(x.shape[1],dtype=torch.float64,requires_grad=True)
    bias=torch.zeros((),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([weights,bias],lr=1,max_iter=80,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(design@weights+bias,labels)+.005*weights.square().sum()
        loss.backward();return loss
    opt.step(closure)
    assert torch.isfinite(weights).all()
    def predict(target):
        score=((target-mu)/sd)@weights.detach().numpy()+bias.item()
        return 1/(1+np.exp(-np.clip(score,-40,40)))
    return predict


def hand_rates(x,train):
    hand=x["hand"].astype(float);unknown=(x["known"]==0);archetype=x["deck"];stage=x["stage"];bucket=(x["nums"][:,3].astype(int)//2).clip(0,4)
    table=np.zeros((2,5,5,hand.shape[1]))
    for hidden in (0,1):
        common=train&(archetype==hidden)
        def rate(mask,prior,mass):
            n=unknown[mask].sum(0)
            return ((hand[mask]*unknown[mask]).sum(0)+mass*prior)/(n+mass)
        base=rate(common,.5,1)
        for k in range(5):
            at=common&(stage==k);prior=rate(at,base,10)
            for b in range(5):table[hidden,k,b]=rate(at&(bucket==b),prior,8)
    return table


def paired_ci(loss_change,groups):
    unique,idx=np.unique(groups,return_inverse=True)
    sizes=np.bincount(idx);sums=np.bincount(idx,weights=loss_change)
    rng=np.random.default_rng(1193107);num=np.zeros(1500);den=np.zeros(1500)
    for k in range(14):
        cells=np.flatnonzero(unique%14==k)
        if not len(cells):continue
        sampled=rng.choice(cells,(1500,len(cells)))
        num+=sums[sampled].sum(1);den+=sizes[sampled].sum(1)
    return np.quantile(num/den,[.025,.975]).tolist()


def complete(x):
    keys=x["group"]*5+x["stage"]
    counts=np.bincount(keys)
    return counts[keys]==2


def test(trainset,features,train,testset,testfeatures,test):
    y=trainset["deck"];truth=testset["deck"][test];stage=testset["stage"][test];groups=testset["group"][test]
    probs={"prior":np.full(len(truth),.5)}
    for name in features:
        probs[name]=fit(features[name][train],y[train])(testfeatures[name][test])
    rates=hand_rates(trainset,train)
    bucket=(testset["nums"][test,3].astype(int)//2).clip(0,4)
    left=rates[0,stage,bucket];right=rates[1,stage,bucket]
    hidden=testset["hand"][test].astype(float);unknown=testset["known"][test]==0
    rows={}
    for name,p in probs.items():
        assert np.isfinite(p).all()
        by={}
        for k in range(5):
            mask=stage==k
            if mask.any():by[str(k)]=metrics(p[mask],truth[mask])
        future=stage>0
        quality=metrics(p[future],truth[future])
        loss=empirical_loss(p[future],truth[future])-empirical_loss(probs["prior"][future],truth[future])
        quality["log_loss_delta_vs_equal_prior_95"]=paired_ci(loss,groups[future])
        for ref in ("current","recent24","frozen_small"):
            diff=empirical_loss(p[future],truth[future])-empirical_loss(probs[ref][future],truth[future])
            quality["log_loss_delta_vs_"+ref]=float(diff.mean())
            quality["log_loss_delta_vs_"+ref+"_95"]=paired_ci(diff,groups[future])
        hp=(1-p[:,None])*left+p[:,None]*right
        mask=unknown&future[:,None]
        hand_result=metrics(hp[mask],hidden[mask])
        no_plays=(left+right)/2
        change=empirical_loss(hp[mask],hidden[mask])-empirical_loss(no_plays[mask],hidden[mask])
        hand_result["log_loss_delta_vs_equal_mixture_95"]=paired_ci(change,np.broadcast_to(groups[:,None],mask.shape)[mask])
        rows[name]=dict(archetype=quality,by_opponent_turns=by,unconfirmed_hand=hand_result)
    known_deck=(1-truth[:,None])*left+truth[:,None]*right
    rows["hand_given_true_deck_diagnostic"]=metrics(known_deck[mask],hidden[mask])
    # At opening every matched pair must receive precisely the same scalar probability.
    for name,p in probs.items():
        for g in np.unique(groups[stage==0]):
            pair=p[(stage==0)&(groups==g)]
            assert len(pair)==2 and abs(pair[0]-pair[1])<1e-6
    directly=testset["played"][test]
    left_signal=directly[:,testset["exclusive_to"]==0].sum(1)>0
    right_signal=directly[:,testset["exclusive_to"]==1].sum(1)>0
    marked=(left_signal^right_signal)&future
    rows["single_deck_signature_seen"]=dict(n=int(marked.sum()),eligible=int(future.sum()),
        correct=int((right_signal[marked]==truth[marked]).sum()),both_lists_seen=int(np.sum(left_signal&right_signal&future)))
    return rows


def main(args):
    root=core_root();rk=Path(__file__).resolve().parent/"raw";torch.set_num_threads(2)
    bundle=json.loads((root/"data/bundle.json").read_bytes());ids=[None]+[c["card_id"] for c in bundle["cards"]]
    model,_=load_weights(args.checkpoint,card_features(bundle),"cpu")
    datasets={};features={};summary={}
    for behavior in ("uniform","board"):
        path=rk/f"archetype-{behavior}.npz"
        with np.load(path) as file:ds={k:file[k] for k in file}
        assert np.array_equal(ds["deck"][ds["stage"]==0].reshape(-1,2),np.tile([0,1],(int(ds["initial_pair_count"]),1)))
        datasets[behavior]=ds
        cached=rk/f"archetype-features-{behavior}.npz"
        if cached.exists():
            with np.load(cached) as cache:
                assert str(cache["cp_sha"])==sha(args.checkpoint) and str(cache["data_sha"])==sha(path)
                features[behavior]={k:cache[k] for k in ("current","recent24","all_public_plays","frozen_small")}
        else:
            feats=shared_features(ds,model,ids)
            np.savez_compressed(cached,**feats,cp_sha=sha(args.checkpoint),data_sha=sha(path));features[behavior]=feats
        summary[behavior]=dict(games=2*int(ds["initial_pair_count"]),matched_openings=int(ds["initial_pair_count"]),total_rows=len(ds["stage"]),
            complete_pair_rows=int(complete(ds).sum()),source=path.name,sha=sha(path))
    experiments={}
    for a,ds in datasets.items():
        train=(ds["roll"]%4!=3)&complete(ds)
        for b,other in datasets.items():
            testmask=(other["roll"]%4==3)&complete(other)
            assert not set(ds["group"][train]).intersection(other["group"][testmask])
            experiments[a+"_to_"+b]=test(ds,features[a],train,other,features[b],testmask)
    atomic_json(args.out,dict(datasets=summary,checkpoint=sha(args.checkpoint),experiments=experiments,archetype_prior=.5,
        holdout="Group by own deck, observer seat and opportunity seed. Both hidden archetypes and every time point for a group share the split. Retain only paired turn opportunities; no seed, dataset deck identity, future action or private hand enters predictors.",
        scope="Two candidate Portalcraft lists, 8 shared and 15 exclusive initial identities. Train/test fixed behavioral policies and a fixed equal prior. Cross-entropy in nats and Brier score are lower-is-better. Unconfirmed-hand probabilities mix training-only class-conditional empirical rates, not an exact hidden-state posterior. The true-deck hand diagnostic still has a misspecified hand model."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
