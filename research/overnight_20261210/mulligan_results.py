"""Compare full-game opening interventions and exact sampling-without-replacement proxies."""
import argparse
from math import comb
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from train import atomic_json


def resampling(delta,own,opp,seeds):
    sums=np.zeros(3000);rng=np.random.default_rng(128991)
    for a in range(7):
        for b in range(7):
            which=(own==a)&(opp==b)
            groups=np.unique(seeds[which])
            y=np.asarray([delta[which&(seeds==g)].mean() for g in groups])
            sums+=rng.choice(y,(len(sums),len(y))).mean(1)/49
    return np.quantile(sums,[.025,.975]).tolist()


def weights(net,obs):
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(obs),48):
            logits,_=net(torch.from_numpy(obs[start:start+48,:observation_width(net)]))
            chunks.append(logits[:,45:61].double().numpy())
    q=np.concatenate(chunks);p=np.exp(q-q.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    return np.eye(16)[q.argmax(1)],p


def proxy(hands,after,decks,own,by):
    early={c for c,x in by.items() if x["card_type"]=="随从" and x["cost"]<=2}
    assert early
    pred=np.zeros((len(hands),16));actual=np.isin(after,list(early)).any(2)
    for i,(h,d) in enumerate(zip(hands,own)):
        good=np.isin(h,list(early));available=sum(c in early for c in decks[d]["card_ids"])-good.sum()
        n=40-len(h)
        for s in range(16):
            kept=[k for k in range(4) if not s&(1<<k)]
            draw=s.bit_count()
            pred[i,s]=1 if good[kept].any() else 1-comb(n-int(available),draw)/comb(n,draw)
    return pred,actual


def collect(parts,checkpoints,out):
    torch.set_num_threads(2)
    keys=("obs","own","opponent","roll","seat","first","seed","hand","post","score","commands","truncated")
    blocks={k:[] for k in keys};meta=[]
    for part in parts:
        with np.load(part) as bank:
            for k in keys:blocks[k].append(bank[k])
            meta.append(dict(source=part.name,sha=sha(part),decisions=int(bank["decisions"]),board=str(bank["board_source"]),binding=str(bank["binding"])))
    ds={k:np.concatenate(v) for k,v in blocks.items()}
    assert len({i["board"] for i in meta})==len({i["binding"] for i in meta})==1
    n=len(ds["own"]);masks=np.arange(16)
    assert len(set(zip(ds["own"],ds["opponent"],ds["roll"],ds["seat"])))==n
    assert len(set(zip(ds["own"],ds["opponent"],ds["seed"])))==n//2
    assert ds["score"].shape==(n,16) and np.isin(ds["score"],(0,.5,1)).all()
    root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes());by={c["card_id"]:c for c in bundle["cards"]}
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    printed=card_features(bundle);policy={};ckpt={}
    policy["keep_all"]=np.eye(16)[np.zeros(n,int)];policy["replace_all"]=np.eye(16)[np.full(n,15)]
    cost=np.array([[by[x]["cost"] for x in h] for h in ds["hand"]])
    costmask=((cost>=4)*(1<<np.arange(4))).sum(1)
    policy["board_mulligan"]=np.eye(16)[costmask];policy["uniform_masks"]=np.full((n,16),1/16)
    for tag,cp in checkpoints:
        model,update=load_weights(cp,printed,"cpu");greedy,sampled=weights(model,ds["obs"])
        policy[tag+"_greedy"]=greedy;policy[tag+"_sampled"]=sampled
        ckpt[tag]=dict(sha=sha(cp),update=update,path=cp.as_posix())
    pgood,observed=proxy(ds["hand"],ds["post"],decks,ds["own"],by)
    score=ds["score"];own=ds["own"];opp=ds["opponent"];seed=ds["seed"]
    aggregate={};mat={};replace=np.array([k.bit_count() for k in masks])
    def summarize(weights):
        result=(weights*score).sum(1)
        return dict(terminal_score=float(result.mean()),score_paired_95=resampling(result,own,opp,seed),
            mean_cards_replaced=float((weights@replace).mean()),early_follower_after_redraw_expected=float(np.mean((weights*pgood).sum(1))),
            early_follower_after_redraw_observed=float(np.mean((weights*observed).sum(1))),
            by_own_deck={str(i):float(result[own==i].mean()) for i in range(7)},
            by_pick_order={k:float(result[ds["first"]==v].mean()) for k,v in (("moves_first",1),("moves_second",0))})
    for name,w in policy.items():
        assert np.allclose(w.sum(1),1) and np.min(w)>=0
        aggregate[name]=summarize(w);mat[name]=(score*w).sum(1)
    delta={}
    for name in policy:
        for ref in ("keep_all","board_mulligan","small1m_greedy","small1m_sampled"):
            if ref not in mat or name==ref:continue
            x=mat[name]-mat[ref]
            delta[name+"__vs__"+ref]=dict(delta=float(x.mean()),paired_95=resampling(x,own,opp,seed))
    atomic_json(out,dict(openings=n,branch_games=n*16,native_decisions=int(ds["commands"].sum()),
        terminated_early_cap=int(ds["truncated"].sum()),seeds=len(set(ds["seed"])),source_parts=meta,
        low_cost_label="at least one follower printed at cost two or less after mulligan and before normal draws",
        policies=aggregate,comparisons=delta,checkpoints=ckpt,
        scope="Only the four-card opening replacement decision differs. All sixteen counterfactual subsets have real engine terminal rewards under a shared subsequent board heuristic and common role-specific tie streams. The policy only sees its own root view; empirical values for sampled policies integrate over the root distribution analytically. No best-of-realized-seed oracle is scored. Paired bootstrap clusters both seats within chance seed and both sides' fixed deck identities. The early-follower proxy is an explicitly narrower hypergeometric probability, not a general opening win target."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--part",type=Path,action="append",required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",nargs=2,action="append",default=[])
    a=p.parse_args();collect(a.part,[(name,Path(cp)) for name,cp in a.checkpoint],a.out)
