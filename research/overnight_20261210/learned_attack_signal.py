"""Read the true probabilities of two legal attack orders under frozen unmodified policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from belief_endgame import BANISH,SWEEP
from evaluate import load_weights,observation_width
from history_signal_game import position
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json


def action_probability(model,g,move,temperature):
    assert g.mask()[move]
    obs=np.frombuffer(g.observation_v6(),np.uint8).copy()
    with torch.inference_mode():
        logits,_=model(torch.from_numpy(obs[:observation_width(model)])[None])
        mask=torch.from_numpy(np.frombuffer(g.mask(),np.uint8).copy()).bool()
        q=logits[0].double().masked_fill(~mask,-torch.inf)
        if temperature==0:return float(int(q.argmax())==move)
        return float((q/temperature).softmax(0)[move])


def measure(core,net,matching,t):
    rows=[];weights=[]
    for hidden in (BANISH,SWEEP):
        _,spec=position(core,hidden,False,matching=matching)
        g=core.scenario(json.dumps(spec));g.set_pov_recording(True);g.step(0)
        order=[];cases=[]
        for seq in ((10,16,0),(16,10,0)):
            child=g.clone_game();ps=[]
            for a in seq:
                assert child.decision_player==1
                ps.append(action_probability(net,child,a,t));child.step(a)
            assert child.decision_player==0
            order.append(float(np.prod(ps)));cases.append(ps)
        assert sum(order)<=1+1e-10
        rows.append(dict(hidden=hidden,lr_rl=order,conditional_factors=cases,other=1-sum(order)));weights.append(order)
    x=np.asarray(weights)*.5;arrive=x.sum();conditional=None
    if arrive>0:
        blind=float(x.sum(1).max()/arrive);observed=float(x.max(0).sum()/arrive)
        assert observed+1e-12>=blind
        conditional=dict(prior_banish_given_reach=float(x[0].sum()/arrive),
            posterior_banish_given_LR=float(x[0,0]/x[:,0].sum()) if x[:,0].sum() else None,
            posterior_banish_given_RL=float(x[0,1]/x[:,1].sum()) if x[:,1].sum() else None,
            optimal_without_order=blind,optimal_with_order=observed,gain=max(0.,observed-blind))
    return dict(weights=rows,probability_of_reaching_paired_decision=float(arrive),conditional=conditional)


def run(weights,out):
    root=core_root();core=load_engine();torch.set_num_threads(2)
    printed=card_features(json.loads((root/"data/bundle.json").read_bytes()));rows=[]
    for cp in weights:
        net,update=load_weights(cp,printed,"cpu")
        rows.append(dict(checkpoint=cp.as_posix(),sha=sha(cp),update=update,
            tests={label:{str(t):measure(core,net,matching,t) for t in (0,1)}
                for label,matching in (("same_identity",True),("different_identities",False))}))
    atomic_json(out,dict(policies=rows,binding=sha(root/"python/swb_core.pyd"),
        scope="Two exact native hidden worlds and two legal three-command opponent lines, with equal prior before the opponent acts. The opponent policy is evaluated on its own actual view at each point; all other actions keep their original probability. Conditional gain applies only after either specified double-attack and end turn is observed. It uses the independently certified win matrix for the observer's next action. Readout of trained models on this artificial setup is distinct from the frequency of the pattern in normal games."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint",type=Path,action="append",required=True)
    a=p.parse_args();run(a.checkpoint,a.out)
