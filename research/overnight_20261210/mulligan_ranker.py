"""A public, one-decision policy fitted to action-centered terminal win targets under a frozen continuation."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from evaluate import load_weights
from model import card_features
from mulligan_results import resampling,weights
from runtime import core_root,sha
from train import atomic_json

SUBSETS=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.float32)


class OpeningFeatures:
    def __init__(self,bundle,decks):
        cardnum={c["card_id"]:i+1 for i,c in enumerate(bundle["cards"])}
        self.lists=[tuple(sorted(cardnum[v] for v in d["card_ids"])) for d in decks]
        self.ids=sorted(set(x for row in self.lists for x in row));self.index={k:i for i,k in enumerate(self.ids)}
        self.cost=np.array([0]+[c["cost"] for c in bundle["cards"]])
        types=sorted(set(c["card_type"] for c in bundle["cards"]))
        self.types=np.array([0]+[types.index(c["card_type"]) for c in bundle["cards"]])
        self.eye=np.eye(len(self.ids),dtype=np.float32)

    def build(self,obs):
        n=len(obs);cards=obs[:,32:64].reshape(n,4,8)
        ids=cards[:,:,0].astype(int)+256*cards[:,:,1].astype(int)
        initial=obs[:,896:976].reshape(n,40,2)
        start=initial[:,:,0].astype(int)+256*initial[:,:,1].astype(int)
        own=np.array([self.lists.index(tuple(row)) for row in start])
        # At mulligan, the own deck and opponent class are public to this player. Never read the opponent deck index.
        opp_class=obs[:,817].astype(int);first=obs[:,3].astype(np.float32)
        identity=self.eye[np.array([[self.index[c] for c in h] for h in ids])]
        retained=np.einsum("mk,nkf->nmf",1-SUBSETS,identity)
        cost=self.cost[ids].clip(0,8);types=self.types[ids]
        hist=np.einsum("mk,nkf->nmf",1-SUBSETS,np.eye(9,dtype=np.float32)[cost])
        counts=np.einsum("mk,nkf->nmf",1-SUBSETS,np.eye(3,dtype=np.float32)[types])
        k=np.broadcast_to(SUBSETS.sum(1)[None,:,None],(n,16,1))
        low=hist[:,:,:3].sum(2,keepdims=True)
        duplicates=np.maximum(retained-1,0).sum(2,keepdims=True)
        curve=np.concatenate([k/4,(k/4)**2,hist,counts,(hist>0).astype(np.float32),low.clip(0,1),duplicates],2)
        deck=np.eye(7,dtype=np.float32)[own][:,None,:,None]
        enemy=np.eye(9,dtype=np.float32)[opp_class][:,None,:,None]
        features=np.concatenate([retained,retained*(k/4),curve,(curve[:,:,None,:]*deck).reshape(n,16,-1),
            (curve[:,:,None,:]*enemy).reshape(n,16,-1),curve*first[:,None,None]],2)
        return features-features.mean(1,keepdims=True)


def dataset(parts):
    keys=("obs","roll","own","opponent","seed","score","hand");entries={k:[] for k in keys}
    for path in parts:
        with np.load(path) as d:
            for k in keys:entries[k].append(d[k])
    return {k:np.concatenate(v) for k,v in entries.items()}


def fit(x,y,lambdas):
    n,m,d=x.shape;rows=x.reshape(-1,d).astype(np.float64);target=(y-y.mean(1,keepdims=True)).ravel()
    # Positive ridge penalties ensure a unique solution, including absent cards and classes.
    gram=rows.T@rows/(n*m);rhs=rows.T@target/(n*m)
    vals,vec=np.linalg.eigh(gram);base=vec.T@rhs
    return {s:vec@(base/(np.maximum(vals,0)+s)) for s in lambdas}


def run(train_parts,test_parts,checkpoint,out):
    torch.set_num_threads(2);raw=core_root();bundle=json.loads((raw/"data/bundle.json").read_bytes());ds=json.loads((raw/"data/decks/fixtures.json").read_bytes())
    builder=OpeningFeatures(bundle,ds)
    d=dataset(train_parts);q=dataset(test_parts)
    assert set(d["seed"]).isdisjoint(q["seed"]) and set(d["roll"])==set(range(16)) and set(q["roll"])==set(range(16,48))
    assert all(np.all(bank["obs"][:,817]==[ds[j]["class_id"] for j in bank["opponent"]]) for bank in (d,q))
    x=builder.build(d["obs"]);val=d["roll"]>=12
    candidates=(.0002,.001,.005,.025,.125)
    models=fit(x[~val],d["score"][~val],candidates);validation={}
    for reg,w in models.items():
        indexes=(x[val]@w).argmax(1)
        validation[reg]=float(d["score"][val][np.arange(len(indexes)),indexes].mean())
    selected=max(candidates,key=lambda s:(validation[s],s))
    w=fit(x,d["score"],[selected])[selected];del x
    model_file=out.with_name("mulligan-ridge-weights.npz")
    np.savez_compressed(model_file,weights=w,penalty=selected,model="retained card, replacement count and curve interactions")
    n=len(q["roll"]);values=np.empty((n,16))
    for start in range(0,n,128):values[start:start+128]=builder.build(q["obs"][start:start+128])@w
    estimate=values.argmax(1)
    cost={c["card_id"]:c["cost"] for c in bundle["cards"]}
    hand=np.vectorize(cost.__getitem__)(q["hand"]);board=((hand>=4)*(1<<np.arange(4))).sum(1)
    model,_=load_weights(checkpoint,card_features(bundle),"cpu");g,p=weights(model,q["obs"])
    score=q["score"];indices=np.arange(n)
    outcomes={"counterfactual_ridge":score[indices,estimate],"board":score[indices,board],"keep_all":score[:,0],
        "small10m_greedy":(score*g).sum(1),"small10m_sampled":(score*p).sum(1)}
    results={};target=outcomes["counterfactual_ridge"]
    for name,y in outcomes.items():
        delta=target-y
        results[name]=dict(terminal_score=float(y.mean()),delta_ridge_minus_policy=float(delta.mean()),
            delta_paired_95=resampling(delta,q["own"],q["opponent"],q["seed"]),
            by_own_deck={str(i):float(y[q["own"]==i].mean()) for i in range(7)})
    centered=score-score.mean(1,keepdims=True);err=(values-centered)**2
    # Equivariance check on real opening hands, with exact action correspondence when two physical slots swap.
    control=q["obs"][:128].copy()
    before=builder.build(control)@w;control[:,32:48]=control[:,32:48].reshape(-1,2,8)[:,::-1].reshape(-1,16)
    after=builder.build(control)@w;masks=np.arange(16);swap=(masks&~3)|((masks&1)<<1)|((masks&2)>>1)
    equiv=float(np.max(np.abs(after-before[:,swap])));assert equiv<1e-5
    atomic_json(out,dict(training_openings=len(d["roll"]),validation_openings=int(val.sum()),independent_openings=n,
        independent_counterfactual_games=n*16,seed_clusters=len(set(q["seed"])),weight_file=model_file.name,weight_sha=sha(model_file),
        penalty=selected,validation=validation,parameters=len(w),mask_equivariance_max_error=equiv,results=results,
        centered_test_mse=float(err.mean()),centered_zero_mse=float(np.mean(centered**2)),
        different_from_board=int(np.count_nonzero(estimate!=board)),sources=[dict(path=p.name,sha=sha(p)) for p in [*train_parts,*test_parts]],
        checkpoint_sha=sha(checkpoint),scope="Ridge uses the public opening only. Predict each candidate's terminal advantage relative to the average of all sixteen replacement subsets, under board-heuristic continuation. Training penalties compared using 12 training and 4 validation repeats; selected penalty refit on all 16 and frozen before evaluating 32 fresh repeats. Confidence intervals cover independent test games, not repeated fits or other continuation policies."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--train",type=Path,nargs="+",required=True);p.add_argument("--test",type=Path,nargs="+",required=True)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.train,a.test,a.checkpoint,a.out)
