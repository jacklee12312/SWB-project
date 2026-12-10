"""Independently test four frozen first-move policies and an identical continuation on each chosen branch."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from continuation_labels import Greedy
from evaluate import load_weights
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine,sha
from tactical_overlay import TacticalOverlay
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
NAMES=("parent","existence","continuation","actual_four")


def summarize(rows,tag):
    samples=16 if tag=="fresh" else 8
    offset=44 if tag=="fresh" else 0
    outputs={}
    for cutoff in (4,8):
        tables=np.zeros((49,samples,5))
        for r in rows:
            wins=[int(0<r["depth"][k]<=cutoff) for k in NAMES]
            tables[r["own"]*7+r["opponent"],r["trial"]-offset]+=[1,*wins]
        base=tables.sum((0,1));idx=np.random.default_rng(328123).integers(0,samples,(5000,49,samples))
        boot=tables[np.arange(49)[None,:,None],idx].sum((1,2))
        delta={}
        for i,j in ((1,0),(2,0),(3,0),(3,1),(3,2)):
            d=(boot[:,i+1]-boot[:,j+1])/boot[:,0]
            delta[NAMES[i]+"_minus_"+NAMES[j]]=dict(change=float((base[i+1]-base[j+1])/base[0]),
                                                    paired_95=np.quantile(d,[.025,.975]).tolist())
        outputs[cutoff]=dict(roots=len(rows),wins={k:int(n) for k,n in zip(NAMES,base[1:])},deltas=delta)
    return outputs


def run(tag):
    root=core_root();core=load_engine();torch.set_num_threads(2)
    fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes());printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    parent_file,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    parent_hash=sha(parent_file);parent,_=load_weights(parent_file,printed,"cpu");follower=Greedy(parent)
    heads={};hashes={"parent":parent_hash};receipts=json.loads((RAW/"continuation-readout-evaluation.json").read_bytes())
    for name in NAMES[1:]:
        path=RAW/(f"continuation-{name}-readout.pt" if name!="actual_four" else "continuation-four-readout.pt")
        expected=receipts["fit"][name]["sha"] if name!="actual_four" else json.loads((RAW/"continuation-horizon-control.json").read_bytes())["new_head"]
        assert sha(path)==expected
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["parent_sha"]==parent_hash
        overlay=TacticalOverlay(parent).eval()
        with torch.no_grad():overlay.readout.weight.copy_(state["readout"])
        heads[name]=overlay;hashes[name]=expected
    rows=[];source={};stats={}
    for behavior in (("uniform","board") if tag=="fresh" else ("4m","10m")):
        file=RAW/f"confirmation-bank-{behavior}.json"
        bank=json.loads(file.read_bytes());assert bank["binding"]==sha(core.__file__)
        source[behavior]=sha(file);stats[behavior]=bank["statistics"] if tag=="fresh" else bank["stats"]
        rows.extend(c|dict(behavior=behavior) for c in bank["cases"])
    excluded=set()
    for split in ("train","development","heldout"):
        excluded.update(r["seed"] for r in json.loads((RAW/f"continuation-{split}.json").read_bytes())["cases"])
    assert all(c["seed"] not in excluded for c in rows)
    output=[]
    for start in range(0,len(rows),24):
        group=rows[start:start+24];roots=[];obs=[];mask=[]
        for r in group:
            w=game(core,[fixtures[r["own"]],fixtures[r["opponent"]]],r["seed"])
            for a in r["prefix"]:assert w.mask()[a];w.step(a)
            assert w.decision_player==r["actor"] and hashlib.sha256(w.observation_v6()).hexdigest()==r["view_sha"]
            assert hashlib.sha256(w.mask()).hexdigest()==r["mask_sha"]
            roots.append(w);obs.append(np.frombuffer(w.observation_v8(),np.uint8));mask.append(np.frombuffer(w.mask(),np.uint8))
        x=torch.from_numpy(np.stack(obs)[:,:2816]);mask=torch.from_numpy(np.stack(mask)).bool()
        with torch.no_grad():
            z,_,f=heads["existence"].components(x)
            assert heads["existence"].active(x).all()
            scores={"parent":z}|{k:z+m.delta(f) for k,m in heads.items()}
            choices={k:s.masked_fill(~mask,-torch.inf).argmax(-1).tolist() for k,s in scores.items()}
        final={};active=[]
        for i,(r,w) in enumerate(zip(group,roots)):
            for a in dict.fromkeys(choices[k][i] for k in NAMES):
                active.append((i,a,w.clone_game(),a))
        for depth in range(1,9):
            future=[]
            for i,a,w,move in active:
                _,done,cut=w.step(move)
                if done or cut or move==0 or w.decision_player!=group[i]["actor"] or depth==8:
                    final[i,a]=depth if w.winner==group[i]["actor"] else 0
                else:future.append((i,a,w))
            if not future:break
            next_moves=follower.choices([w for _,_,w in future]);active=[(*v,a) for v,a in zip(future,next_moves)]
        for i,r in enumerate(group):
            output.append({k:r[k] for k in ("own","opponent","trial","seed","actor","behavior")}
                          |dict(actions={k:choices[k][i] for k in NAMES},depth={k:final[i,choices[k][i]] for k in NAMES}))
        follower.chunks.clear()
    summary={"all":summarize(output,tag)}
    for b in source:summary[b]=summarize([r for r in output if r["behavior"]==b],tag)
    atomic_json(RAW/f"continuation-confirm-{tag}.json",dict(binding=sha(core.__file__),models=hashes,banks=source,bank_stats=stats,
        summary=summary,cases=output,scope="Frozen first-action scoring and one shared, observation-only parent continuation. Source positions selected offline by a rule search. Confirmation uses no optimizer or model selection. Strata are ordered deck pairs; chance seeds are resampled together across both occupancy behaviors."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("fresh","sampled"));run(p.parse_args().tag)
