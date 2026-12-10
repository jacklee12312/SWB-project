"""Protect the normal policy distribution while learning a rare public-clock decision."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from board_clock_learning import positions,examples,evaluate
from board_clock_policy import BoardClockPolicy
from evaluate import load_weights
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine,sha
from scripted import board_move
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
SEEDS={"train":(59310517,4),"development":(60310517,2),"heldout":(61310517,4)}


def normal_bank(core,decks,split):
    seed,reps=SEEDS[split];records=[];counts=[]
    for repeat in range(reps):
        for i,a in enumerate(decks):
            for j,b in enumerate(decks):
                s=seed+repeat*19289+i*127+j;g=game(core,[a,b],s)
                choices=np.random.default_rng(s+121);reservoir=np.random.default_rng(s+1979);states=[];seen=0
                for t in range(2001):
                    if g.terminated or g.truncated:break
                    acts=g.legal_actions()
                    if len(acts)>1:
                        obs=g.observation_v8();mask=g.mask();seen+=1
                        if len(states)<16:states.append((obs,mask))
                        else:
                            index=int(reservoir.integers(seen))
                            if index<16:states[index]=(obs,mask)
                        act=board_move(np.frombuffer(obs,np.uint8),acts,choices)
                    else:act=acts[0]
                    g.step(act)
                assert g.terminated or g.truncated
                records.extend(states);counts.append(dict(seed=s,steps=t,eligible=seen,sampled=len(states)))
    return dict(obs=torch.from_numpy(np.stack([np.frombuffer(v,np.uint8) for v,_ in records])),
                mask=torch.from_numpy(np.stack([np.frombuffer(m,np.uint8) for _,m in records])).bool()),counts


def base_outputs(parent,data):
    with torch.inference_mode():
        data["base"]=torch.cat([parent(x[:,:2816])[0] for x in data["obs"].split(48)])


def kl(model,d,idx):
    x=d["base"][idx].masked_fill(~d["mask"][idx],-1e8);dz,_=model.adjustment(d["obs"][idx])
    y=(d["base"][idx]+dz).masked_fill(~d["mask"][idx],-1e8)
    lp=F.log_softmax(x,-1);lq=F.log_softmax(y,-1)
    return (lp.exp()*(lp-lq)).sum(-1),(x.argmax(1)!=y.argmax(1))


def ce(model,d,idx):
    dz,_=model.adjustment(d["obs"][idx]);z=(d["base"][idx]+dz).masked_fill(~d["mask"][idx],-1e8)
    losses=F.cross_entropy(z,d["action"][idx],reduction="none")
    return (losses*d["weight"][idx]).sum()/d["weight"][idx].sum()


def measure(model,ordinary,tactical):
    with torch.inference_mode():
        score=float(ce(model,tactical,slice(None)))
        sums=[0.,0.]
        for ix in torch.arange(len(ordinary["obs"])).split(128):
            k,d=kl(model,ordinary,ix);sums[0]+=float(k.sum());sums[1]+=float(d.sum())
    return dict(tactical_ce=score,normal_kl=sums[0]/len(ordinary["obs"]),disagree=sums[1]/len(ordinary["obs"]))


def fit(parent,visible,ordinary,task):
    best=None;results=[]
    for penalty in (1.,8.,64.,256.):
        torch.manual_seed(6117);m=BoardClockPolicy(parent,visible).eval();trainable={k:p for k,p in m.named_parameters() if p.requires_grad}
        opt=torch.optim.AdamW(trainable.values(),lr=.025,weight_decay=.002);gen=torch.Generator().manual_seed(6117)
        for epoch in range(49):
            if epoch:
                for idx in torch.randperm(len(task["train"]["obs"]),generator=gen).split(64):
                    ix=torch.randint(len(ordinary["train"]["obs"]),(96,),generator=gen)
                    opt.zero_grad(set_to_none=True);k,_=kl(m,ordinary["train"],ix)
                    (ce(m,task["train"],idx)+penalty*k.mean()).backward()
                    torch.nn.utils.clip_grad_norm_(trainable.values(),2.);opt.step()
            if epoch%4:continue
            z=measure(m,ordinary["development"],task["development"])
            ok=z["normal_kl"]<=.01 and z["disagree"]<=.01
            row=dict(penalty=penalty,epoch=epoch,eligible=ok,**z);results.append(row)
            if ok and (best is None or z["tactical_ce"]<best[0]["tactical_ce"]):
                best=(row,{k:p.detach().cpu().clone() for k,p in trainable.items()})
    assert best is not None
    return best,results


def run():
    torch.set_num_threads(2);core=load_engine();root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes())
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());printed=card_features(bundle)
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    base,_=load_weights(ref,printed,"cpu");base.requires_grad_(False);base.eval()
    raw=torch.load(ref,map_location="cpu",weights_only=False);spec=raw["spec"];update=raw["update"];del raw
    normal={};records={};task={}
    for split in ("train","development","heldout"):
        normal[split],records[split]=normal_bank(core,decks,split);base_outputs(base,normal[split])
        if split!="heldout":
            roots,meta=positions(core,split);task[split]=examples(core,roots,meta);base_outputs(base,task[split])
        print(split,"normal",len(normal[split]["obs"]),flush=True)
    roots,meta=positions(core,"heldout",seed_offset=7931033)
    arms={"parent":base};fit_results={};weights={}
    for mode in ("masked","visible"):
        (selected,w),curve=fit(base,mode=="visible",normal,task)
        model=BoardClockPolicy(base,mode=="visible").eval()
        with torch.no_grad():
            for key,p in model.named_parameters():
                if key in w:p.copy_(w[key])
        held=measure(model,normal["heldout"],task["development"])
        weights_file=RAW/f"clock-rehearsal-{mode}.weights.pt"
        newspec=dict(spec,board_clock=mode,board_clock_source=sha(root/"src/board_history.rs"),board_clock_policy=sha(LAB/"board_clock_policy.py"),
                     weights_only_parent=sha(ref))
        torch.save(dict(spec=newspec,update=update,model=model.state_dict(),rehearsal_design=sha(RAW/"clock-rehearsal-design.json")),weights_file)
        loaded,u=load_weights(weights_file,printed,"cpu");assert u==update
        fit_results[mode]=dict(selected=selected,candidates=curve,ordinary_heldout_kl=held["normal_kl"],ordinary_heldout_disagree=held["disagree"])
        weights[mode]=dict(path=weights_file.name,sha=sha(weights_file));arms[mode]=loaded
        print(mode,selected,fit_results[mode]["ordinary_heldout_disagree"],flush=True)
    results={k:evaluate(core,m,roots,meta,tape_base=71231519) for k,m in arms.items()}
    end={}
    for metric in ("won","two_plan_win","own_turn_unresolved"):
        by={k:np.array([int(r[metric]) for r in rows]).reshape(48,2,8) for k,rows in results.items()}
        diff=(by["visible"]-by["masked"]).mean((1,2)).reshape(-1,2)
        ix=np.random.default_rng(528321).integers(0,24,(5000,24,2));bs=diff[ix,np.arange(2)[None,None,:]].mean((1,2))
        end[metric]=dict(counts={k:int(x.sum()) for k,x in by.items()},games=768,delta=float(diff.mean()),paired_95=np.quantile(bs,[.025,.975]).tolist())
    atomic_json(RAW/"clock-rehearsal-results.json",dict(binding=sha(core.__file__),parent=sha(ref),weights=weights,training=fit_results,
        ordinary_counts={k:dict(games=len(rows),sampled=sum(r["sampled"] for r in rows),seen=sum(r["eligible"] for r in rows)) for k,rows in records.items()},
        summary=end,geometry=meta,cases=results,ordinary_games=records,design="raw/clock-rehearsal-design.json"))


if __name__=="__main__":run()
