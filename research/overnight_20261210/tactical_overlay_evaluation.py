"""Play the frozen parent and fitted overlay on untrained normal roots, then score actual outcomes."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def evaluate(cores,decks,rows,model):
    w=observation_width(model);results=[]
    for start in range(0,len(rows),32):
        part=rows[start:start+32];worlds=[];path=[[] for _ in part]
        for r in part:
            g=game(cores,[decks[r["own"]],decks[r["opponent"]]],r["seed"])
            for a in r["prefix"]:assert g.mask()[a];g.step(a)
            assert g.decision_player==r["actor"];worlds.append(g)
        live=list(range(len(worlds)))
        for _ in range(8):
            if not live:break
            obs=np.stack([np.frombuffer(worlds[i].observation_v8()[:w],np.uint8) for i in live])
            mask=np.stack([np.frombuffer(worlds[i].mask(),np.uint8) for i in live])
            with torch.no_grad():
                logits,_=model(torch.from_numpy(obs))
                actions=logits.masked_fill(~torch.from_numpy(mask).bool(),-torch.inf).argmax(-1).tolist()
            pending=[]
            for i,a in zip(live,actions):
                g=worlds[i];_,d,c=g.step(a);path[i].append(a)
                if not (d or c or a==0 or g.decision_player!=part[i]["actor"]):pending.append(i)
            live=pending
        for i,r in enumerate(part):results.append(dict(won=worlds[i].winner==r["actor"],actions=path[i]))
    return results


def summarize(rows,first_trial,trials):
    if not rows:return {}
    group=np.zeros((49,trials,3))
    for r in rows:
        i=r["own"]*7+r["opponent"];t=r["trial"]-first_trial;assert 0<=t<trials
        group[i,t]+=[1,r["parent"]["won"],r["overlay"]["won"]]
    draws=np.random.default_rng(731933).integers(0,trials,size=(5000,49,trials))
    totals=group[np.arange(49)[None,:,None],draws].sum((1,2))
    delta=(totals[:,2]-totals[:,1])/np.maximum(1,totals[:,0]);n=len(rows)
    return dict(roots=n,parent_wins=int(group[:,:,1].sum()),overlay_wins=int(group[:,:,2].sum()),
        delta=(group[:,:,2].sum()-group[:,:,1].sum())/n,paired_game_95=np.quantile(delta,[.025,.975]).tolist(),
        gains=sum(r["overlay"]["won"] and not r["parent"]["won"] for r in rows),
        losses=sum(r["parent"]["won"] and not r["overlay"]["won"] for r in rows),
        first_action_changed=sum(r["overlay"]["actions"][0]!=r["parent"]["actions"][0] for r in rows))


def run():
    torch.set_num_threads(2);core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    overlay=RAW/"tactical-residual-10m.weights.pt";fit=json.loads((RAW/"tactical-residual-fit.json").read_bytes())
    assert sha(overlay)==fit["weights"] and sha(parent)==fit["parent"]
    train={r["seed"] for split in ("train","development") for r in json.loads((RAW/f"tactical-teacher-{split}.json").read_bytes())["cases"]}
    rows=[];summary={}
    test=json.loads((RAW/"tactical-teacher-heldout.json").read_bytes())
    for r in test["cases"]:rows.append(r|dict(source="new",has_witness=bool(r["witness"])))
    for behavior in ("uniform","board"):
        bank=json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())
        for r in bank["cases"]:rows.append(r|dict(source="archived",behavior=behavior,has_witness=True))
    assert not train & {r["seed"] for r in rows}
    for name,file in (("parent",parent),("overlay",overlay)):
        m,_=load_weights(file,printed,"cpu")
        results=evaluate(core,decks,rows,m)
        for r,result in zip(rows,results):r[name]=result
        print(name,len(results),flush=True)
    for label,pred,first in (("new_positive",lambda r:r["source"]=="new" and r["has_witness"],20),
                              ("new_all",lambda r:r["source"]=="new",20),
                              ("new_no_proved_four_command_win",lambda r:r["source"]=="new" and not r["has_witness"],20),
                              ("archived_mixed",lambda r:r["source"]=="archived",0)):
        summary[label]=summarize([r for r in rows if pred(r)],first,8)
    for r in rows:r.pop("prefix")
    atomic_json(RAW/"tactical-residual-evaluation.json",dict(binding=sha(core.__file__),parent=fit["parent"],overlay=fit["weights"],cases=rows,
        summary=summary,scope="Real game continuation, greedy as seen by the active seat, at most eight commands before control leaves or passes. All matched roots evaluated for both policies. The primary new_positive endpoint conditions on existence of at least one actual-seed winning action within four commands, not guaranteed win across hidden worlds. Pair differences use game-seed block bootstrap within the ordered deck matchup, preserving all selected roots and both behavior banks at each chance seed. Weights and epoch selected without using the held-out set."))


if __name__=="__main__":run()
