"""Value of the opponent's publicly reported redraw count as a post-lock signal."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch

from evaluate import load_weights
from model import card_features
from mulligan_results import weights, resampling
from runtime import core_root,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
COUNT=np.array([k.bit_count() for k in range(16)])
BITS=2**np.arange(4)
COMMON=("obs","roll","seed","seat","own","opponent","first","hand","post","score")


def read(parts):
    chunks=defaultdict(list)
    for path in parts:
        with np.load(path) as db:
            for key in COMMON:chunks[key].append(db[key])
    return {k:np.concatenate(v) for k,v in chunks.items()}


def policy_context(data,bundle,fixtures,network):
    by={c["card_id"]:c for c in bundle["cards"]}
    cheap=[cid for cid,c in by.items() if c["card_type"]=="随从" and c["cost"]<=2]
    cards=data["hand"];playable=np.isin(data["post"],cheap).any(2)
    expensive=np.vectorize(lambda c:by[c]["cost"]>=4)(cards)
    index=lambda bits:np.eye(16)[(bits*BITS).sum(1)]
    greedy,sampled=weights(network,data["obs"])
    n=len(cards)
    policies=dict(uniform=np.full((n,16),1/16),board=index(expensive),retain_cheap_follower=index(~np.isin(cards,cheap)),
                  small10m_greedy=greedy,small10m_sampled=sampled)
    classes=[fixtures[i]["class_id"] for i in data["own"]]
    # The person watching the redraw knows the opposing class, their own list and who went first.
    contexts={"hand":[(c,) for c in classes],
              "terminal":[(c,int(viewer),int(first)) for c,viewer,first in zip(classes,data["opponent"],data["first"])]}
    return policies,contexts,{"hand":playable.astype(float),"terminal":1-data["score"].astype(float)}


def fit(keys,ys,prob):
    base=defaultdict(lambda:np.zeros(2));full=defaultdict(lambda:np.zeros(2))
    for key,y,p in zip(keys,ys,prob):
        base[key]+=np.array([p@y,p.sum()])
        for r in range(5):
            take=COUNT==r
            full[key+(r,)]+=np.array([p[take]@y[take],p[take].sum()])
    centers={k:(n+.5)/(d+1) for k,(n,d) in base.items()}
    rates={k:(n+24*centers[k[:-1]])/(d+24) for k,(n,d) in full.items()}
    return centers,rates


def evaluate(train,test,held,mode,label):
    pa,ka,ya=train;pb,kb,yb=test
    a,b=fit(ka[label],ya[label],pa[mode]);base=[];with_count=[]
    for key,y,p in zip(kb[label],yb[label],pb[mode]):
        z=np.array([b.get(key+(r,),a[key]) for r in COUNT]);base.append(p@((y-a[key])**2));with_count.append(p@((y-z)**2))
    base=np.array(base);with_count=np.array(with_count);gain=base-with_count
    prob=pb[mode];yy=yb[label]
    conditional={}
    for r in range(5):
        mask=COUNT==r
        mass=float(prob[:,mask].sum())
        conditional[str(r)]=dict(expected_openings=mass,observed_outcome=float((prob[:,mask]*yy[:,mask]).sum()/mass) if mass else None)
    return dict(brier_without=float(base.mean()),brier_with=float(with_count.mean()),improvement=float(gain.mean()),
                paired_95=resampling(gain,held["own"],held["opponent"],held["seed"]),outcome_by_count=conditional)


def run():
    torch.set_num_threads(2);root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes());ds=json.loads((root/"data/decks/fixtures.json").read_bytes())
    train_files=sorted(RAW.glob("mulligan-intervention-*.npz"));test_files=sorted(RAW.glob("mulligan-heldout-*.npz"))
    train,test=read(train_files),read(test_files)
    assert set(train["seed"]).isdisjoint(test["seed"]) and (len(train["seed"]),len(test["seed"]))==(1568,3136)
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");net,_=load_weights(ref,card_features(bundle),"cpu")
    dev,held=[policy_context(data,bundle,ds,net) for data in (train,test)]
    results={mode:{label:evaluate(dev,held,test,mode,label) for label in ("hand","terminal")} for mode in dev[0]}
    atomic_json(RAW/"redraw-count-prediction.json",dict(training_openings=len(train["seed"]),heldout_openings=len(test["seed"]),
        heldout_seeds=len(set(test["seed"])),heldout_branches=test["post"].shape[0]*16,results=results,
        parent_sha=sha(ref),sources={path.name:sha(path) for path in train_files+test_files},
        method="All 16 redraw subsets have physical post-redraw cards and complete board-policy terminal scores. The opposing policy either selects one subset or analytically averages its probability over all subsets. Class-only hand predictor and opposing-class x viewer-deck x first-player terminal predictor are estimated on the earlier openings. Conditional count bins shrink toward that same baseline by 24 prior openings. Paired CIs cluster seats within chance seed and stratify by decks. Lower Brier is better. Positive improvement favors knowing the count. The binary hand target means a printed follower of cost <=2 after replacement and before ordinary draws. This measures predictive information, not a policy win-rate improvement."))


if __name__=="__main__":run()
