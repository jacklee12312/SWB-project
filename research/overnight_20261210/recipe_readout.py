"""Measure the information value of the new tokens on outcome-certified, held-out two-plan tactics."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights
from model import card_features
from recipe_policy import RecipePolicy,name_table
from runtime import core_root,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def read(split):
    p=RAW/("recipe-puzzles-"+split+".npz")
    with np.load(p) as z:
        x=torch.from_numpy(z["obs"]);a=torch.from_numpy(z["actions"]).long();y=torch.from_numpy(z["labels"]).long()
    assert torch.equal(x[::2,:2988],x[1::2,:2988]) and torch.equal(1-y[::2],y[1::2])
    return x,a,y,sha(p)


def selected(logits,a):return logits.gather(1,a)


def rate(z,y):
    return dict(correct=int((z.argmax(1)==y).sum()),positions=len(y),accuracy=float((z.argmax(1)==y).float().mean()),
        paired_both_correct=int(((z.argmax(1)==y).reshape(-1,2).all(1)).sum()),
        mean_cross_entropy=float(torch.nn.functional.cross_entropy(z,y)))


def run():
    torch.set_num_threads(2);torch.manual_seed(51107)
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes());features=card_features(bundle);names=name_table(bundle)
    parent=next(RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt"))
    base,_=load_weights(parent,features,"cpu")
    data={};base_scores={}
    for split in ("development","heldout"):
        x,a,y,stamp=read(split);data[split]=(x,a,y,stamp)
        logits=[]
        with torch.inference_mode():
            for start in range(0,len(x),32):
                scores,_=base(x[start:start+32,:2816]);logits.append(selected(scores,a[start:start+32]))
        base_scores[split]=torch.cat(logits)
    stats={}
    for name in ("masked","visible"):
        model=RecipePolicy(base,names,name=="visible")
        # Directly optimize the candidate residual at the 12 (begin fusion) source coefficient.
        # The tested pair contains no target references, so this is the exact policy-head objective.
        def tensors(split):
            x,actions,y,_=data[split]
            raw=x[:,1808:2704].reshape(len(x),112,8)
            rows=torch.arange(len(x))[:,None]
            src=raw[rows,actions,1].long()-3
            assert (raw[rows,actions,0]==12).all() and (raw[rows,actions,2]==0).all()
            return model.features(x)[rows,src],y
        train,y=tensors("development");test,ytest=tensors("heldout")
        optim=torch.optim.AdamW(model.adjust.parameters(),lr=.03,weight_decay=0)
        initial=rate(base_scores["heldout"],ytest)
        for _ in range(48):
            optim.zero_grad(set_to_none=True)
            logits=base_scores["development"]+model.adjust(train)[:,:,12]
            torch.nn.functional.cross_entropy(logits,y).backward();optim.step()
        with torch.no_grad():
            all_scores=base_scores["heldout"]+model.adjust(test)[:,:,12]
            x,aa,_,_=data["heldout"]
            # Re-enter the full 112-way model; equality verifies the cached optimization path.
            for i in range(0,len(x),32):
                actual=selected(model(x[i:i+32])[0],aa[i:i+32]);torch.testing.assert_close(actual,all_scores[i:i+32],atol=2e-5,rtol=1e-5)
            stats[name]=dict(before=initial,after=rate(all_scores,ytest),development=rate(base_scores["development"]+model.adjust(train)[:,:,12],y),
                trainable=model.adjust.weight.numel(),source_kind_row=model.adjust.weight[12].tolist())
    assert stats["masked"]["after"]["accuracy"]==.5 and stats["visible"]["after"]["accuracy"]>.95
    atomic_json(RAW/"recipe-readout.json",dict(results=stats,matches={"development_pairs":len(data["development"][0])//2,"heldout_pairs":len(data["heldout"][0])//2},
        dataset_sha={s:d[3] for s,d in data.items()},base=sha(parent),iterations=48,optimizer="AdamW lr=.03, zero weight decay",
        scope="Frozen 10M Small Transformer plus zero-initialized, parameter-matched 693-parameter candidate/value residual. Training uses outcome labels on the two registered plans. Held-out scores use the full model. This tests identifiability and learnability on constructed puzzles, not overall PPO playing strength or the frequency of this recipe."))


if __name__=="__main__":run()
