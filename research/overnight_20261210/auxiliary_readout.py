"""Calibration of the learned PPO auxiliary head on independent, matched normal games."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from archetype_belief import complete,metrics
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from train import atomic_json


def run(checkpoint,out):
    torch.set_num_threads(2);raw=Path(__file__).resolve().parent/"raw";root=core_root()
    model,update=load_weights(checkpoint,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
    results={}
    with torch.inference_mode():
        for policy in ("uniform","board"):
            path=raw/("archetype-"+policy+".npz")
            with np.load(path) as f:ds={k:f[k] for k in ("obs","roll","group","stage","deck")}
            select=(ds["roll"]%4==3)&complete(ds);obs=ds["obs"][select];y=ds["deck"][select];stage=ds["stage"][select]
            probs=[]
            for start in range(0,len(obs),64):
                x=torch.from_numpy(obs[start:start+64,:observation_width(model)])
                train_logits,train_v,aux=model.forward_with_belief(x)
                if start==0:
                    deploy_logits,deploy_v=model(x)
                    torch.testing.assert_close(train_logits,deploy_logits,rtol=0,atol=0)
                    torch.testing.assert_close(train_v,deploy_v,rtol=0,atol=0)
                probs.extend(torch.sigmoid(aux).tolist())
            p=np.asarray(probs)
            for g in np.unique(ds["group"][select][stage==0]):
                pair=p[(stage==0)&(ds["group"][select]==g)];assert len(pair)==2 and abs(pair[0]-pair[1])<1e-6
            results[policy]=dict(all_after_opening=metrics(p[stage>0],y[stage>0]),by_turn={str(k):metrics(p[stage==k],y[stage==k]) for k in range(5)},
                test_source=path.name,source_sha=sha(path))
    atomic_json(out,dict(checkpoint_sha=sha(checkpoint),update=update,policies=results,
        scope="Evaluation of the actual PPO auxiliary scalar on the held-out opportunity seeds. Policy and value deployed without that head were checked for exact equality with the supervised forward. Labels are never supplied to the model."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.checkpoint,a.out)
