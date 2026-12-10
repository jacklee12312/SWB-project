"""Check slot-order separability in actual game views, frozen PPO, and a directed event readout."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from belief_endgame import BANISH,SWEEP,STEALTH
from history_signal_game import LEFT,BIG,SLOW
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json


def build_pair(core,variant,role):
    rng=np.random.default_rng(813100+variant)
    ss=sorted(rng.choice(5,2,replace=False).tolist())
    ts=sorted(rng.choice(5,2,replace=False).tolist())
    def formation(pair,main,health,enemies):
        return [dict(card=LEFT if k in pair else SLOW,atk=main if k in pair else 0,hp=health if k in pair else 2,
                     can_attack=enemies) for k in range(max(pair)+1)]
    targets=formation(ts,1,5+variant%4,False) if role=="target" else []
    hand=[STEALTH,BIG] if variant%2 else [BIG,STEALTH]
    spec=dict(seed=213701+variant,turn=7,
        me=dict(class_id=1,hp=10+variant%9,turns_started=4,max_pp=6,pp=0,hand=hand,deck=[SLOW]*(3+variant%7),board=targets),
        opp=dict(class_id=6,hp=1+variant%5,turns_started=3,max_pp=3,pp=3,hand=[BANISH if variant%2 else SWEEP],
                 deck=[SLOW]*4,board=formation(ss,1,6+variant%3,True)))
    result=[];masks=[]
    for reverse in (False,True):
        g=core.scenario(json.dumps(spec));g.set_pov_recording(True);g.step(0)
        sources=list(reversed(ss)) if role=="source" and reverse else ss
        destinations=([1+k for k in (list(reversed(ts)) if reverse else ts)] if role=="target" else [0,0])
        for u,v in zip(sources,destinations):
            a=10+6*u+v;assert g.mask()[a];g.step(a)
        assert g.mask()[0];g.step(0);assert g.decision_player==0
        result.append(np.frombuffer(g.observation_v6(),np.uint8).copy());masks.append(np.frombuffer(g.mask(),np.uint8).copy())
    different=np.flatnonzero(result[0]!=result[1])
    col=10 if role=="source" else 11
    assert np.array_equal(masks[0],masks[1]) and len(different)==2
    assert all(1408<=k<1696 and (k-1408)%12==col for k in different),(variant,role,different)
    return np.stack(result),np.stack(masks)


def directed(obs):
    hist=obs[:,1408:1696].reshape(-1,24,12)
    out=[]
    for row in hist:
        attacks=row[(row[:,0]==10)&(row[:,1]==1)][:2]
        assert len(attacks)==2
        out.append(attacks[0,10:12].astype(float)-attacks[1,10:12].astype(float))
    return np.stack(out)


def test_role(core,model,variant_count,role):
    pairs=[build_pair(core,v,role) for v in range(variant_count)]
    obs=np.concatenate([pair[0] for pair in pairs]);masks=np.concatenate([pair[1] for pair in pairs])
    flags=np.tile(np.array([1.,-1.]),len(pairs)) # ascending, descending in chronological order
    dirs=directed(obs)
    validation=np.arange(len(obs))//2%3==2
    projected={}
    for fields,features in (("no_order",np.zeros((len(dirs),1))),("source_only",dirs[:,:1]),("target_only",dirs[:,1:]),("directed_both",dirs)):
        design=np.column_stack([np.ones(len(dirs)),features])
        coeff=np.linalg.lstsq(design[~validation],flags[~validation],rcond=None)[0]
        score=design[validation]@coeff;prediction=np.where(score>=0,1,-1)
        projected[fields]=dict(heldout_correct=int((prediction==flags[validation]).sum()),heldout_n=int(validation.sum()),weights=coeff.tolist())
    assert projected["directed_both"]["heldout_correct"]==int(validation.sum())
    cfg=model.cfg;width=observation_width(model);outputs={}
    for horizon in (0,24):
        model.cfg=replace(cfg,history=horizon)
        logits=[];vals=[]
        with torch.inference_mode():
            for start in range(0,len(obs),32):
                x=torch.from_numpy(obs[start:start+32,:width]);mask=torch.from_numpy(masks[start:start+32]).bool()
                p,v=model(x);logits.append(p.masked_fill(~mask,-torch.inf).softmax(-1));vals.append(v)
        p=torch.cat(logits);v=torch.cat(vals);tv=(p[::2]-p[1::2]).abs().sum(1)/2
        dv=(v[::2]-v[1::2]).abs()
        outputs[f"H{horizon}"]=dict(max_policy_tv=tv.max().item(),mean_policy_tv=tv.mean().item(),
            greedy_action_changed=int((p[::2].argmax(1)!=p[1::2].argmax(1)).sum()),
            max_abs_value_difference=dv.max().item(),mean_abs_value_difference=dv.mean().item())
        if horizon==0 or role=="target":
            # Input to the history tensor is bit identical; batching can allow tiny BLAS roundoff.
            assert float(tv.max())<3e-6 and float(dv.max())<3e-6
    model.cfg=cfg
    return dict(pairs=len(pairs),heldout_pairs=int(validation.sum()//2),packed_differing_event_column=10 if role=="source" else 11,
                frozen_network=outputs,directed_least_squares=projected)


def main(cp,out,count):
    torch.set_num_threads(2);core=load_engine();root=core_root()
    model,_=load_weights(cp,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
    assert model.cfg.history==24
    tests={k:test_role(core,model,count,k) for k in ("source","target")}
    atomic_json(out,dict(variant_count=count,checkpoint_sha=sha(cp),binding_sha=sha(root/"python/swb_core.pyd"),tests=tests,
        scope="Matched imported positions with two opposite attack orders, variable target/source slots, HP, hand order and deck length. Each pair differs in exactly two slot bytes for one role. Held-out split is by base position. Least-squares predicts chronological ascending or descending order; this is a supervised representability check, not policy success or a natural correlation with hidden cards."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--count",type=int,default=120)
    args=p.parse_args();main(args.checkpoint,args.out,args.count)
