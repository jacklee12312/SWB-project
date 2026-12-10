"""Measure learned sensitivity to one public effect on real, fixed face-attack opportunities."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import load_weights, observation_width
from model import card_features
from runtime import core_root, sha
from train import atomic_json


def run(data, checkpoint, out):
    torch.set_num_threads(2)
    with np.load(data) as ds:
        obs, mask = ds["obs"], ds["mask"]
        immune, additive, seeds = ds["immune"], ds["additive"], ds["seeds"]
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    network, update=load_weights(checkpoint,printed,"cpu")
    width=observation_width(network)
    rows=[]
    for label, eligible, offsets in (("immune",immune,[2975,2978,2981,2984,2987]),
                                     ("permanent_additive",additive>0,[2973,2974])):
        selected=np.flatnonzero(eligible)
        deltas=[]
        for at in range(0,len(selected),48):
            ids=selected[at:at+48]
            original=obs[ids].copy()
            counterfactual=original.copy()
            counterfactual[:,offsets]=0
            assert np.any(original[:,offsets]!=0,axis=1).all()
            legal=torch.from_numpy(mask[ids]).bool()
            with torch.inference_mode():
                # Hold all other bytes, including the legitimate public past, fixed. This
                # intervenes on an input feature, not on the rules state or future trajectory.
                score,value=network(torch.from_numpy(original[:,:width].copy()))
                no_score,no_value=network(torch.from_numpy(counterfactual[:,:width].copy()))
                def outcomes(logits):
                    logits=logits.masked_fill(~legal,-torch.inf)
                    face_probability=logits.softmax(-1)[:,10:40:6].sum(1)
                    return face_probability,logits.argmax(1)
                face,best=outcomes(score);no_face,no_best=outcomes(no_score)
            deltas.extend((int(seed),float(f),float(v),bool(changed)) for seed,f,v,changed in
                          zip(seeds[ids],face-no_face,value-no_value,best!=no_best))
        if not deltas:
            continue
        values=np.asarray(deltas)
        games=np.unique(values[:,0])
        signed=np.asarray([values[values[:,0]==s,1].mean() for s in games])
        rng=np.random.default_rng(672137)
        boot=signed[rng.integers(len(signed),size=(4000,len(signed)))].mean(1)
        rows.append(dict(effect=label,decisions=len(values),games=len(games),
                         paired_situations_mean_face_probability_delta=float(values[:,1].mean()),
                         equal_game_mean_face_probability_delta=float(signed.mean()),
                         equal_game_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                         mean_absolute_face_probability_delta=float(np.abs(values[:,1]).mean()),
                         mean_absolute_value_delta=float(np.abs(values[:,2]).mean()),
                         greedy_actions_changed=int(values[:,3].sum()),
                         max_absolute_face_probability_delta=float(np.abs(values[:,1]).max())))
    atomic_json(out,dict(checkpoint_sha=sha(checkpoint),update=update,dataset_sha=sha(data),
                         model_observation_width=width,rows=rows,
                         scope="Conditional on controlled uniform-policy visits with a legal face attack and an affected opponent across 24 selected ordered matchups. Model input intervention only; no claim that an attack into immunity is always wrong, or that probability changes equal match regret."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.data,args.checkpoint,args.out)
