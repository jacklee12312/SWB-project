"""Predict the conditional expected multiset of unknown hand slots using entitled observations."""
from pathlib import Path
import argparse

import numpy as np
import torch

from runtime import sha
from train import atomic_json


def read(path):
    with np.load(path) as bank:return {k:bank[k] for k in bank}


def design(d,kind):
    # Known-card counts may also have unconfirmed duplicate copies; keep that identity's output live.
    cols=[d["numbers"],np.eye(9)[d["classes"][:,0]]]
    if kind in ("current","recent","history"):
        cols.extend([d[k] for k in ("board","grave","known")])
    if kind in ("recent","history"):cols.append(d["recent"])
    if kind=="history":cols.append(d["plays"])
    return np.column_stack(cols).astype(np.float32)


def fit_prior(d,selected):
    y=d["label"][selected].astype(float);classes=d["classes"][selected,1]
    global_p=(y.sum(0)+.5)/(y.sum()+.5*y.shape[1])
    out=np.zeros((9,y.shape[1]))
    for c in range(9):
        subset=y[classes==c].sum(0)
        out[c]=(subset+64*global_p)/(subset.sum()+64)
    return out


def fit(d,train,kind,prior):
    design_train=design(d,kind)[train];mean=design_train.mean(0);scale=design_train.std(0).clip(.35,None)
    def features(x):return torch.tensor(((x-mean)/scale).clip(-10,10),dtype=torch.float32)
    x=features(design_train)
    y=torch.tensor(d["label"][train],dtype=torch.float32)
    offsets=torch.from_numpy(np.log(prior[d["classes"][train,1]]).astype(np.float32))
    w=torch.zeros(x.shape[1],y.shape[1],requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=35,history_size=6,line_search_fn="strong_wolfe")
    mass=y.sum()
    def closure():
        opt.zero_grad()
        ll=(offsets+x@w).log_softmax(1)
        loss=-(ll*y).sum()/mass+.001*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    @torch.no_grad()
    def predict(test):
        base=torch.from_numpy(np.log(prior[test["classes"][:,1]]).astype(np.float32))
        return (base+features(design(test,kind))@w).softmax(1).numpy().astype(float)
    return predict


def bootstrap(delta,mass,decks,seed):
    # Two observers and all turns of each simulated match stay in the same cluster.
    by=[]
    for pair in sorted(set(decks.tolist())):
        idx=decks==pair
        cases=np.array([[delta[idx&(seed==s)].sum(),mass[idx&(seed==s)].sum()] for s in np.unique(seed[idx])])
        by.append(cases)
    rng=np.random.default_rng(988171);sums=np.zeros((2000,2))
    for cases in by:
        sample=rng.integers(len(cases),size=(len(sums),len(cases)))
        sums+=cases[sample].sum(1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist()


def score(data,mask,predictions):
    y=data["label"][mask];lower=data["known"][mask];n=data["numbers"][mask,2]
    m=y.sum(1);assert np.array_equal(m+lower.sum(1),n)
    results={};responses={}
    for name,full in predictions.items():
        p=full[mask];expected=lower+m[:,None]*p
        err=float(np.max(np.abs(expected.sum(1)-n)));assert err<2e-5 and np.min(expected-lower)>=-1e-12
        loss=-(y*np.log(p.clip(1e-30,1))).sum(1)
        responses[name]=loss
        results[name]=dict(log_loss_per_unknown_slot=float(loss.sum()/m.sum()),
            expected_count_abs_error_per_hand=float(np.abs(expected-(y+lower)).sum(1).mean()),
            maximum_hand_size_error=err)
    for name,ref in (("basic","class_prior"),("current","basic"),("recent","current"),("history","recent"),("history","class_prior")):
        delta=responses[name]-responses[ref]
        results[name]["delta_vs_"+ref]=float(delta.sum()/m.sum())
        results[name]["interval_vs_"+ref]=bootstrap(delta,m,data["match"][mask],data["seed"][mask])
    return dict(games=len(np.unique(data["seed"][mask])),rows=len(y),unknown_slots=int(m.sum()),
        generated_other_slots=int(y[:,-1].sum()),guaranteed=int(lower.sum()),examples_with_known_and_unknown_same_identity=int(((y[:,:-1]>0)&(lower[:,:-1]>0)).any(1).sum()),
        scores=results)


def run(folder,out):
    torch.set_num_threads(2);sets={};info={}
    for name in ("uniform","board","small4m"):
        path=folder/f"residual-hand-{name}.npz"
        if not path.exists():
            if name=="small4m":continue
            raise FileNotFoundError(path)
        d=read(path);sets[name]=d;assert np.all(d["label"]>=0)
        info[name]=dict(games=int(d["games"]),decisions=int(d["decisions"]),samples=len(d["roll"]),identities=len(d["vocab"]),file=path.name,sha=sha(path))
    outputs={}
    for name in ("uniform","board"):
        d=sets[name];train=d["roll"]%4!=3;prior=fit_prior(d,train)
        methods={kind:fit(d,train,kind,prior) for kind in ("basic","current","recent","history")}
        for target,ds in sets.items():
            assert np.array_equal(d["vocab"],ds["vocab"])
            keep=(ds["roll"]%4==3) if target!="small4m" else np.ones(len(ds["roll"]),bool)
            assert not set(ds["seed"][keep]).intersection(d["seed"][train])
            pred={"class_prior":prior[ds["classes"][:,1]],**{k:f(ds) for k,f in methods.items()}}
            outputs[name+"_to_"+target]=score(ds,keep,pred)
    atomic_json(out,dict(data=info,results=outputs,scope="Per-unknown-slot log loss of the predicted identity, natural logarithms. Zero-residual hands add no slots to log loss; all hands count in the hand-size check. Twenty repeats per ordered pair for artificial behavior, every fourth repeat held out, all seats and turns grouped by game, paired seed bootstrap within 49 deck strata. Class-conditional count prior; basic uses only class, hand size, turns, HP, resources and guaranteed count; current adds public board, graveyard, known identities; recent adds enemy plays among 24 most recent events; history also adds full public play counts. The fixed 98 starting identities plus OTHER cover all hands. Predictions are normalized conditional mean counts and preserve the guaranteed lower bounds. They do not represent a joint distribution over whole hands or enforce unseen construction upper bounds."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--folder",type=Path,default=Path("raw"));p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.folder,a.out)
