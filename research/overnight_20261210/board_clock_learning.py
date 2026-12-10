"""Fit a card-conditioned public-clock adapter on native tactical plans, then execute frozen policies."""
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from artifact_stages import pick
from board_clock_policy import BoardClockPolicy
from continuation_labels import Greedy
from evaluate import load_weights
from model import card_features
from public_clock_decision import build, outcome, SPELL
from runtime import core_root,load_engine,sha
from train import atomic_json


RAW=Path(__file__).resolve().parent/"raw"
CARDS={"train":[10001110,10101110,10201110,10301110],
       "development":[10401120,10501110,10703110],"heldout":[10801120,10902110,90001110,90004120]}
COUNTS={"train":48,"development":16,"heldout":48}
OFFSETS={"train":1741030,"development":3741030,"heldout":5741030}


def positions(core,split,seed_offset=None):
    offset=OFFSETS[split] if seed_offset is None else seed_offset
    groups=[];records=[];rng=random.Random(offset);seeds=iter(range(offset,offset+2000))
    for i in range(COUNTS[split]):
        order=i%2==0
        att,other=rng.sample(CARDS[split],2)
        geo=dict(own_hp=rng.randint(1,3),enemy_hp=rng.randint(1,2),turn=rng.choice([11,13,15,17,19]),
                 attacker=att,other=other,attack=rng.randint(2,5),enemy_attack=rng.randint(8,10))
        for s in seeds:
            pair=build(core,s,order,True,geo)
            if pair:break
        assert pair
        worlds,proof=pair
        assert all(w.observation_v8()[6]==1 for w in worlds)
        groups.append(worlds);records.append(dict(index=i,seed=s,ward_first=order,geometry=geo,v7_hash=proof["packed_v7"]))
    return groups,records


def examples(core,groups,meta):
    rows=[];masks=[];target=[];weights=[]
    for roots,r in zip(groups,meta):
        for stage,w in enumerate(roots):
            plan="end" if stage==0 else "sacrifice"
            tapes=range(r["seed"]+12000000,r["seed"]+12000040)
            # For second-stage roots the initial spell and target are the same before the chance draw.
            # The subsequent face attack is supervised only when it is actually revealed as legal.
            for tape in tapes:
                play=outcome(core,w,tape,plan)
                if play["won"]:break
            assert play["won"]
            game=w.diagnostic_future_chance_clone(tape)
            for step,a in enumerate(play["commands"]):
                assert game.decision_player==0 and game.mask()[a]
                rows.append(np.frombuffer(game.observation_v8(),np.uint8));masks.append(np.frombuffer(game.mask(),np.uint8))
                target.append(a);weights.append(1. if step==0 else .5)
                game.step(a)
            assert game.winner==0
    return dict(obs=torch.from_numpy(np.stack(rows)),mask=torch.from_numpy(np.stack(masks)).bool(),
                action=torch.tensor(target),weight=torch.tensor(weights))


def fit(model,d,dev):
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=.025,weight_decay=.002)
    gen=torch.Generator().manual_seed(6117)
    def objective(data,ids):
        delta,_=model.adjustment(data["obs"][ids]);mask=data["mask"][ids]
        ce=F.cross_entropy((delta+data["base"][ids]).masked_fill(~mask,-1e9),data["action"][ids],reduction="none")
        wt=data["weight"][ids]
        return (wt*ce).sum()/wt.sum()
    def measure():
        with torch.no_grad():return float(objective(dev,slice(None)))
    curve=[measure()];picked=0;best=curve[0]
    def parameters():return {k:v.detach().clone() for k,v in model.named_parameters() if v.requires_grad}
    weights=parameters()
    for epoch in range(1,65):
        for idx in torch.randperm(len(d["obs"]),generator=gen).split(64):
            optimizer.zero_grad(set_to_none=True);objective(d,idx).backward()
            torch.nn.utils.clip_grad_norm_(trainable,2.);optimizer.step()
        curve.append(measure())
        if curve[-1]<best:best=curve[-1];picked=epoch;weights=parameters()
    with torch.no_grad():
        for k,p in model.named_parameters():
            if k in weights:p.copy_(weights[k])
    return weights,dict(epoch=picked,development=curve,parameters=sum(p.numel() for p in trainable))


def evaluate(core,model,roots,meta,tape_base=23481001):
    policy=Greedy(model);cases=[]
    for start in range(0,len(roots),8):
        worlds=[];info=[]
        for pairs,r in zip(roots[start:start+8],meta[start:start+8]):
            for stage,w in enumerate(pairs):
                play=pick(core,w,lambda d:d["type"]=="play" and d["card"]==SPELL);assert play is not None
                obs=torch.from_numpy(np.frombuffer(w.observation_v8()[:policy.width],np.uint8).copy())[None]
                with torch.no_grad():logits,_=model(obs)
                restricted="sacrifice" if logits[0,play]>logits[0,0] else "end"
                for j in range(8):
                    tape=tape_base+101*r["index"]+j
                    alt=outcome(core,w,tape,restricted)
                    worlds.append(w.diagnostic_future_chance_clone(tape))
                    info.append(dict(geometry=r["index"],seed=r["seed"],stage=stage,tape=tape,first=None,commands=[],
                                     two_plan=restricted,two_plan_win=bool(alt["won"])))
        active=list(range(len(worlds)))
        for _ in range(4):
            if not active:break
            actions=policy.choices([worlds[i] for i in active]);next_ids=[]
            for i,a in zip(active,actions):
                w=worlds[i];info[i]["commands"].append(a)
                if info[i]["first"] is None:info[i]["first"]=a
                _,end,cut=w.step(a)
                if not end and not cut and a!=0 and w.decision_player==0:next_ids.append(i)
            active=next_ids
        for w,row in zip(worlds,info):
            row["won"]=w.winner==0
            row["own_turn_unresolved"]=not w.terminated and not w.truncated and w.decision_player==0
        cases+=info;policy.chunks.clear()
    return cases


def run():
    torch.set_num_threads(2);core=load_engine()
    all_blocks={};all_meta={};datasets={}
    for split in COUNTS:
        groups,meta=positions(core,split)
        all_meta[split]=meta
        if split=="heldout":all_blocks[split]=groups
        else:datasets[split]=examples(core,groups,meta)
        print(split,len(groups),flush=True)
    sets=[{r["seed"] for r in v} for v in all_meta.values()];assert sum(map(len,sets))==len(set.union(*sets))
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    parent_file,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    base,_=load_weights(parent_file,printed,"cpu");base.requires_grad_(False)
    for d in datasets.values():
        with torch.no_grad():d["base"]=torch.cat([base(x[:,:2816])[0] for x in d["obs"].split(48)])
    results={"parent":evaluate(core,base,all_blocks["heldout"],all_meta["heldout"])};training={}
    for mode in ("masked","visible"):
        torch.manual_seed(6117)
        model=BoardClockPolicy(base,mode=="visible").eval()
        weights,stats=fit(model,datasets["train"],datasets["development"])
        path=RAW/f"board-clock-{mode}-readout.pt"
        torch.save(dict(weights=weights,parent=sha(parent_file),epoch=stats["epoch"]),path)
        trained=torch.load(path,map_location="cpu",weights_only=True)
        assert all(torch.equal(p,trained["weights"][k]) for k,p in model.named_parameters() if p.requires_grad)
        training[mode]=dict(**stats,sha=sha(path))
        results[mode]=evaluate(core,model,all_blocks["heldout"],all_meta["heldout"])
    summary={}
    for metric in ("won","two_plan_win","own_turn_unresolved"):
        values={k:np.array([int(r[metric]) for r in v]).reshape(COUNTS["heldout"],2,8) for k,v in results.items()}
        # Fixed ward placements each represent half the workload. Bootstrap whole held-out geometries within placement.
        diff=(values["visible"]-values["masked"]).mean((1,2)).reshape(-1,2)
        rng=np.random.default_rng(613712);indices=rng.integers(0,len(diff),(5000,len(diff),2))
        delta=diff[indices,np.arange(2)[None,None,:]].mean((1,2))
        summary[metric]=dict(games=values["parent"].size,counts={k:int(x.sum()) for k,x in values.items()},
            by_stage={k:x.sum((0,2)).tolist() for k,x in values.items()},visible_minus_masked=float(diff.mean()),
            paired_geometry_95=np.quantile(delta,[.025,.975]).tolist())
    atomic_json(RAW/"board-clock-learned-decisions.json",dict(binding=sha(core.__file__),parent=sha(parent_file),
        design="board-clock-readout-design.json",source_ids=CARDS,geometry=all_meta,training=training,summary=summary,cases=results,
        scope="Frozen base and two matched trainable adapters; both can learn static public board context. Development selects one epoch before evaluation of the held-out card identities. All free-policy returns run the model again after every own choice. Bounds and confidence intervals concern these deliberately matched imported endgames."))


if __name__=="__main__":run()
