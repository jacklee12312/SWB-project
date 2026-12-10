"""Can a frozen PPO encoder recover order-sensitive rule outcomes after adding slot embeddings?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import load_weights
from model import card_features
from ordered_board import add_order
from runtime import core_root,sha
from train import atomic_json


class Probe(nn.Module):
    def __init__(self, policy, mode):
        super().__init__()
        self.policy=add_order(policy,mode)
        d=policy.cfg.width
        self.readout=nn.Sequential(nn.Linear(d,48),nn.GELU(),nn.Linear(48,1))
        self.cache=None
        self.policy.output_norm.register_forward_hook(self.save_global)

    def save_global(self,_module,_args,output):
        self.cache=output[:,0]

    def forward(self,obs):
        self.policy(obs)
        result=self.readout(self.cache).squeeze(-1)
        self.cache=None
        return result


def metrics(p, obs, y, indices):
    with torch.inference_mode():
        assert len(indices)>0
        scores=torch.cat([p(obs[subset]) for subset in indices.split(64)])
        expected=y[indices]
        return dict(bce=float(F.binary_cross_entropy_with_logits(scores,expected)),
                    accuracy=float(((scores>0)==(expected>0)).float().mean()),
                    pair_correct=float((scores[1::2]>scores[::2]+1e-5).float().mean()))


def run(checkpoint,data,out,steps):
    torch.set_num_threads(2)
    base=np.load(data)
    obs=torch.from_numpy(base["obs"][:,:2816].copy())
    y=torch.tensor(base["labels"],dtype=torch.float32)
    groups=base["groups"]
    split=lambda mask:torch.from_numpy(np.flatnonzero(mask))
    train,val,test=split(groups%5<3),split(groups%5==3),split(groups%5==4)
    assert len(set(groups[train].tolist()) & set(groups[test].tolist()))==0
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    results=[]
    for seed in (41,73,107):
        for mode in ("masked","visible"):
            policy,_=load_weights(checkpoint,printed,"cpu")
            torch.manual_seed(seed)
            probe=Probe(policy,mode)
            params=[p for p in probe.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.003,weight_decay=.001)
            sampler=torch.Generator().manual_seed(seed+337)
            best=float("inf");best_weights=None;best_step=0
            zero=metrics(probe,obs,y,test)
            for step in range(1,steps+1):
                idx=train[torch.randint(len(train),(32,),generator=sampler)]
                prediction=probe(obs[idx])
                loss=F.binary_cross_entropy_with_logits(prediction,y[idx])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                if step%15==0:
                    value=metrics(probe,obs,y,val)["bce"]
                    if value<best:
                        best=value;best_weights=[p.detach().clone() for p in params];best_step=step
            assert best_weights is not None
            with torch.no_grad():
                for param,best_param in zip(params,best_weights):
                    param.copy_(best_param)
            results.append(dict(mode=mode,seed=seed,steps=steps,selected_step=best_step,initial=zero,
                                validation_bce=best,heldout=metrics(probe,obs,y,test),trainable=sum(p.numel() for p in params)))
            atomic_json(out,dict(checkpoint=sha(checkpoint),data=sha(data),complete=len(results)==6,results=results,
                                 train_pairs=len(train)//2,val_pairs=len(val)//2,test_pairs=len(test)//2,
                                 train_groups=len(set(groups[train].tolist())),test_groups=len(set(groups[test].tolist())),
                                 task="Frozen Tiny trunk, balanced mirrored cases, read out which Last Words occupied the free hand slot. Both arms have the same parameter shapes. Partition by scenario before pairing."))
            print(mode,seed,best_step,results[-1]["heldout"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=300)
    args=p.parse_args()
    run(args.checkpoint,args.data,args.out,args.steps)
