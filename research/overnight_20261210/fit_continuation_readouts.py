"""Matched readouts for existence versus actual frozen-continuation labels on independent mixed tactics."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from tactical_overlay import TacticalOverlay
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def prepare(split,model):
    path=RAW/f"continuation-{split}.npz";meta=json.loads((RAW/f"continuation-{split}.json").read_bytes())
    assert sha(path)==meta["dataset"]
    with np.load(path) as z:
        obs=torch.tensor(z["obs"][:,:observation_width(model)]);part={k:torch.tensor(z[k]) for k in ("q","exist","qstable","estable","mask","parent_action")}
    part["mask"]=part["mask"].bool();part["parent_action"]=part["parent_action"].long()
    assert model.active(obs).all()
    scores=[];feats=[]
    for group in obs.split(48):
        z,_,f=model.components(group);scores.append(z);feats.append(f)
    part.update(scores=torch.cat(scores),features=torch.cat(feats),cases=meta["cases"])
    indices=torch.arange(len(obs));part["recoverable"]=(part["q"][indices,part["parent_action"]]==0)&(part["q"]==1).any(1)
    return part


def loss(model,d,kind,idx):
    stable=d["qstable" if kind=="continuation" else "estable"][idx].bool()
    negative=(d["q" if kind=="continuation" else "exist"][idx]==0)
    logits=d["scores"][idx];mask=d["mask"][idx];adapted=logits+model.delta(d["features"][idx])
    old=F.log_softmax(logits.masked_fill(~mask,-1e9),-1);new=F.log_softmax(adapted.masked_fill(~mask,-1e9),-1)
    kl=(old.exp()*(old-new)).sum(1);cost=kl.clone();strong=stable.any(1)
    if strong.any():
        z=adapted[strong];support=(stable|negative)[strong];target=stable[strong]
        cost[strong]=torch.logsumexp(z.masked_fill(~support,-1e9),1)-torch.logsumexp(z.masked_fill(~target,-1e9),1)+.15*kl[strong]
    weight=1+3*d["recoverable"][idx].float()
    return (cost*weight).sum()/weight.sum()


def evaluate(d,actions):
    scores={k:d["q"][torch.arange(len(a)),a].numpy().astype(int) for k,a in actions.items()}
    rows=[]
    for i,r in enumerate(d["cases"]):
        rows.append(dict(seed=r["seed"],behavior=r["behavior"],actor=r["actor"],own=r["own"],opponent=r["opponent"],trial=r["trial"],
            recoverable=bool(d["recoverable"][i]),possible=bool((d["q"][i]==1).any()),
            actions={k:int(a[i]) for k,a in actions.items()},outcomes={k:int(a[i]) for k,a in scores.items()}))
    results={}
    for name,subset in (("all",rows),("parent_fails_but_one_move_recovers",[r for r in rows if r["recoverable"]]),
                        ("parent_already_wins",[r for r in rows if r["outcomes"]["parent"]==1])):
        if not subset:continue
        tables=np.zeros((49,8,4))
        for r in subset:tables[r["own"]*7+r["opponent"],r["trial"]-36]+=[1,*r["outcomes"].values()]
        draw=np.random.default_rng(1241133).integers(0,8,(5000,49,8))
        s=tables[np.arange(49)[None,:,None],draw].sum((1,2));base=tables.sum((0,1));delta={}
        for left,right,label in ((2,1,"existence_minus_parent"),(3,1,"continuation_minus_parent"),(3,2,"continuation_minus_existence")):
            ok=s[:,0]>0;changes=(s[ok,left]-s[ok,right])/s[ok,0]
            delta[label]=dict(delta=float((base[left]-base[right])/base[0]),paired_game_95=np.quantile(changes,[.025,.975]).tolist())
        results[name]=dict(roots=len(subset),wins={k:int(v) for k,v in zip(actions,base[1:])},deltas=delta)
    return rows,results


def fit_head(model,training,development,kind):
    with torch.no_grad():model.readout.weight.zero_()
    optimizer=torch.optim.AdamW(model.readout.parameters(),lr=.003,weight_decay=.01)
    generator=torch.Generator().manual_seed(9631)
    def dev_loss():
        with torch.no_grad():return float(loss(model,development,kind,slice(None)))
    curve=[dev_loss()];best=curve[0];chosen=0;weights=model.readout.weight.detach().clone()
    for epoch in range(1,33):
        for ids in torch.randperm(len(training["scores"]),generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss(model,training,kind,ids).backward()
            torch.nn.utils.clip_grad_norm_(model.readout.parameters(),2.)
            optimizer.step()
        curve.append(dev_loss())
        if curve[-1]<best:
            best=curve[-1];chosen=epoch;weights=model.readout.weight.detach().clone()
    return chosen,curve,weights


def run():
    torch.manual_seed(9631);torch.set_num_threads(2);root=core_root();printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");parent_sha=sha(ref);parent,_=load_weights(ref,printed,"cpu")
    m=TacticalOverlay(parent).eval()
    data={s:prepare(s,m) for s in ("train","development","heldout")}
    seedsets=[{r["seed"] for r in d["cases"]} for d in data.values()]
    assert not any(seedsets[i]&seedsets[j] for i,j in ((0,1),(0,2),(1,2)))
    train=data["train"];dev=data["development"];test=data["heldout"];fit={};actions={"parent":test["parent_action"]}
    for kind in ("existence","continuation"):
        chosen,curves,weights=fit_head(m,train,dev,kind)
        path=RAW/f"continuation-{kind}-readout.pt"
        torch.save(dict(readout=weights,parent_sha=parent_sha,epoch=chosen,kind=kind),path)
        restored=torch.load(path,map_location="cpu",weights_only=True)
        assert torch.equal(restored["readout"],weights)
        with torch.no_grad():
            m.readout.weight.copy_(restored["readout"])
            logits=test["scores"]+m.delta(test["features"])
            actions[kind]=logits.masked_fill(~test["mask"],-torch.inf).argmax(1)
        fit[kind]=dict(epoch=chosen,development_curve=curves,sha=sha(path),first_changes=int((actions[kind]!=actions["parent"]).sum()))
    rows,summary=evaluate(test,actions)
    nominal=test["scores"].masked_fill(~test["mask"],-torch.inf).argmax(1)
    atomic_json(RAW/"continuation-readout-evaluation.json",dict(parent=parent_sha,fit=fit,
        mirrored_baseline_argmax_differences=int((nominal!=actions["parent"]).sum()),summary=summary,cases=rows,
        scope="Two identical 256-coefficient readouts with different demonstrated action targets. Held-out labels were kept out of optimizer, weighting and epoch selection. Select one first move using player observation, then use the fixed parent at all later decisions. All returns in the table are outcomes of native branches actually rolled out for the selected first action. Under this finite, seeded evaluation the one-move ceiling requires an oracle over candidate outcomes, so it is diagnostic rather than deployable."))


if __name__=="__main__":run()
