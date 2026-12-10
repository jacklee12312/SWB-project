"""Fit only the frozen policy's new candidate readout and choose an epoch on reserved seeds."""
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


def get(split,model):
    file=RAW/f"tactical-teacher-{split}.npz";meta=json.loads((RAW/f"tactical-teacher-{split}.json").read_bytes())
    assert sha(file)==meta["dataset"]
    with np.load(file) as z:
        obs=torch.tensor(z["obs"][:,:observation_width(model)]);mask=torch.tensor(z["mask"]).bool()
        labels=torch.tensor(z["labels"]);stable=torch.tensor(z["stable"]).bool()
    assert torch.equal(mask,labels!=-2) and not (stable&(labels!=1)).any()
    assert model.active(obs).all()
    scores=[];features=[]
    for batch in obs.split(48):
        score,_,feat=model.components(batch);scores.append(score);features.append(feat)
    return dict(features=torch.cat(features),scores=torch.cat(scores),mask=mask,stable=stable,known=stable|(labels==0))


def objective(model,part,indices=None):
    x=part if indices is None else {k:v[indices] for k,v in part.items()}
    scores=x["scores"];logits=scores+model.delta(x["features"]);strong=x["stable"].any(1)
    parent=F.log_softmax(scores.masked_fill(~x["mask"],-1e9),-1)
    new=F.log_softmax(logits.masked_fill(~x["mask"],-1e9),-1)
    kl=(parent.exp()*(parent-new)).sum(1)
    loss=kl.clone()
    if strong.any():
        valid=logits[strong].masked_fill(~x["known"][strong],-1e9)
        win=logits[strong].masked_fill(~x["stable"][strong],-1e9)
        loss[strong]=torch.logsumexp(valid,-1)-torch.logsumexp(win,-1)+.15*kl[strong]
    return loss.mean()


def run():
    torch.manual_seed(9631);torch.set_num_threads(2)
    root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes())
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    design=json.loads((RAW/"tactical-distillation-design.json").read_bytes());assert sha(parent)==design["parent"]
    base,update=load_weights(parent,card_features(bundle),"cpu");model=TacticalOverlay(base).eval()
    train=get("train",model);dev=get("development",model)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==256
    train_keys={r["seed"] for r in json.loads((RAW/"tactical-teacher-train.json").read_bytes())["cases"]}
    dev_keys={r["seed"] for r in json.loads((RAW/"tactical-teacher-development.json").read_bytes())["cases"]}
    assert not train_keys&dev_keys
    opt=torch.optim.AdamW(model.readout.parameters(),lr=.003,weight_decay=.01)
    curves=[]
    def measure(epoch):
        with torch.no_grad():return dict(epoch=epoch,train=float(objective(model,train)),development=float(objective(model,dev)))
    curves.append(measure(0));best=curves[0]["development"];chosen=0;weight=model.readout.weight.detach().clone()
    gen=torch.Generator().manual_seed(9631)
    for epoch in range(1,33):
        for idx in torch.randperm(len(train["scores"]),generator=gen).split(64):
            opt.zero_grad(set_to_none=True);loss=objective(model,train,idx);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.readout.parameters(),2.);opt.step()
        curves.append(measure(epoch))
        if curves[-1]["development"]<best:
            chosen=epoch;best=curves[-1]["development"];weight=model.readout.weight.detach().clone()
    with torch.no_grad():model.readout.weight.copy_(weight)
    assert all(p.grad is None for p in model.base.parameters())
    checkpoint=RAW/"tactical-residual-10m.weights.pt"
    src=torch.load(parent,map_location="cpu",weights_only=False)
    torch.save(dict(spec=dict(src["spec"],tactical_residual="low_hp",tactical_parent_sha=design["parent"]),update=update,model=model.state_dict(),
        weights_only_deployment=True,selected_epoch=chosen),checkpoint)
    restored,_=load_weights(checkpoint,card_features(bundle),"cpu")
    with np.load(RAW/"tactical-teacher-development.npz") as z:obs=torch.tensor(z["obs"][:12,:observation_width(model)])
    with torch.no_grad():
        logits,value=model(obs);other,v=restored(obs);assert torch.equal(logits,other) and torch.equal(value,v)
        parent_logits,parent_value=base(obs);assert torch.equal(value,parent_value)
        if chosen==0:assert torch.equal(logits,parent_logits)
    atomic_json(RAW/"tactical-residual-fit.json",dict(parent=sha(parent),weights=sha(checkpoint),weights_file=checkpoint.name,parameters=256,
        parent_trainable=0,chosen_epoch=chosen,curve=curves,train_roots=len(train["scores"]),development_roots=len(dev["scores"]),
        strong_train=int(train["stable"].any(1).sum()),strong_development=int(dev["stable"].any(1).sum()),
        objective="For at least one stable positive, negative log mass of demonstrated stable winning options among stable positives and proved negatives, plus 0.15*KL(parent||overlay). All other sampled decisions use only KL anchoring on full legal support. No held-out data in selection.",restored_bit_exact=True))


if __name__=="__main__":run()
