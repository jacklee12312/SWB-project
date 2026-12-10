"""Held-out prediction of the Reanimate identity law from a frozen policy and observer-derived evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from evaluate import load_weights
from model import card_features
from rule_audit import walk
from runtime import core_root, load_engine, sha
from train import atomic_json

def generate(out,trials):
    core=load_engine();root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes())
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    costs={c["card_id"]:c["cost"] for c in bundle["cards"] if c["cost"] is not None}
    indices={c["card_id"]:i+1 for i,c in enumerate(bundle["cards"])}
    cards=[0]+[c["card_id"] for c in bundle["cards"]]
    thresholds={}
    for rule in bundle["rules"]:
        for node in walk(rule):
            if node.get("kind")=="reanimate":thresholds.setdefault(rule["card_id"],set()).add(node["amount"])
    samples=[];labels=[];threshold=[];split=[];jobs=[];source=[]
    total_games=total_steps=0
    for trial in range(trials):
        # Train, validation and test use entire, disjoint sets of chance seeds and per-game policy RNGs.
        partition=0 if trial%5<3 else trial%5-2
        for i,da in enumerate(decks):
            for j,db in enumerate(decks):
                seed=6091123+trial*1009+7*i+j;rng=np.random.default_rng(seed)
                g=core.Game(da["card_ids"],da["class_id"],db["card_ids"],db["class_id"],seed)
                g.set_pov_recording(True);g.reset(seed);total_games+=1
                while not g.terminated:
                    obs=np.frombuffer(g.observation_v5(),np.uint8);legal=g.legal_actions();total_steps+=1
                    relevant=set()
                    for a in legal:
                        if 1<=a<=9:
                            off=32+8*(a-1);idx=int(obs[off])+(int(obs[off+1])<<8)
                            relevant.update(thresholds.get(cards[idx],()))
                    if relevant:
                        view=json.loads(g.player_information(g.decision_player))
                        # Independent labels use the complete public event list, never the sidecar under test.
                        deaths=Counter(e["card"] for e in view["observed_events"] if e["owner"]==0 and e["kind"]=="follower_destroyed")
                        for ceiling in sorted(relevant):
                            allowed=[cid for cid in deaths if cid in costs and costs[cid]<=ceiling]
                            best=max((costs[cid] for cid in allowed),default=-1)
                            target={indices[cid]:deaths[cid] for cid in allowed if costs[cid]==best} or {0:1}
                            samples.append(obs.copy());labels.append(target);threshold.append(ceiling)
                            split.append(partition);jobs.append(seed);source.append((i,j))
                    g.step(int(rng.choice(legal)))
    # The output vocabulary follows the public rulebook (all printed followers), independent of holdout observations.
    vocab=[0]+[indices[c["card_id"]] for c in bundle["cards"] if c["card_type"]=="随从" and c["cost"] is not None and c["cost"]<=max(threshold)]
    mapping={v:i for i,v in enumerate(vocab)}
    targets=np.zeros((len(samples),len(vocab)),np.float32)
    for i,hist in enumerate(labels):
        n=sum(hist.values())
        for key,count in hist.items():targets[i,mapping[key]]=count/n
    np.savez_compressed(out,obs=np.stack(samples),labels=targets,split=np.asarray(split),games=np.asarray(jobs),
                        ceiling=np.asarray(threshold),vocab=np.asarray(vocab),decks=np.asarray(source))
    print(json.dumps(dict(games=total_games,decisions=total_steps,examples=len(samples),partitions=np.bincount(split).tolist(),vocab=len(vocab))),flush=True)

def tensor_feature(net,obs,ceilings,kind):
    captured=[]
    h=net.output_norm.register_forward_hook(lambda module,args,output:captured.append(output[:,0].detach()))
    try:
        with torch.inference_mode():
            rows=[]
            for i in range(0,len(obs),64):
                x=obs[i:i+64];net(x[:,:2816])
                if kind=="current_grave":
                    slot=x[:,304:400].reshape(-1,32,3)
                    ids=slot[...,0].long()+256*slot[...,1].long()
                    flags=slot[...,2].long()
                    weights=(((flags&7)>=2)&((flags&7)<=4)&((flags&32)>0)).float()
                else:
                    slot=x[:,2822:2886].reshape(-1,16,4)
                    ids=slot[...,0].long()+256*slot[...,1].long()
                    weights=slot[...,2].float()+256*slot[...,3].float()
                    if kind=="blind":weights=torch.zeros_like(weights)
                emb=net.identity.weight + net.content(net.printed)
                memory=(emb[ids]*weights[...,None]).sum(1)/weights.sum(1,keepdim=True).clamp_min(1).sqrt()
                rows.append(torch.cat([captured.pop(),memory,ceilings[i:i+len(x),None]/10],1))
            return torch.cat(rows).clone()
    finally:h.remove()

def score(probs,y):
    tv=(probs-y).abs().sum(-1)/2
    return dict(total_variation=float(tv.mean()),brier=float((probs-y).square().sum(-1).mean()),
                log_loss=float(-(y*probs.clamp_min(1e-12).log()).sum(-1).mean()),
                expected_top1=float(y.gather(1,probs.argmax(1,keepdim=True)).mean()))

def fit(data,checkpoint,out):
    ds=np.load(data);obs=torch.from_numpy(ds["obs"]);y=torch.from_numpy(ds["labels"])
    split=torch.from_numpy(ds["split"]);ceil=torch.from_numpy(ds["ceiling"]).float()
    root=core_root();bundle=json.loads((root/"data/bundle.json").read_bytes());torch.set_num_threads(2)
    net,_=load_weights(checkpoint,card_features(bundle),"cpu")
    partition=[split==k for k in range(3)]
    groups=[set(ds["games"][s.numpy()]) for s in partition]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
    rows=[];losses={}
    for kind in ("blind","current_grave","public_deaths"):
        features=tensor_feature(net,obs,ceil,kind).detach().clone()
        mu=features[partition[0]].mean(0);sd=features[partition[0]].std(0).clamp_min(.1)
        features=(features-mu)/sd
        for seed in (41,73,107):
            torch.manual_seed(seed)
            head=nn.Sequential(nn.Linear(features.shape[1],96),nn.GELU(),nn.Linear(96,y.shape[1]))
            opt=torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01)
            train=torch.nonzero(partition[0]).flatten();best_loss=float("inf");best=None
            for epoch in range(50):
                for ix in train[torch.randperm(len(train))].split(128):
                    loss=-(y[ix]*head(features[ix]).log_softmax(-1)).sum(-1).mean()
                    opt.zero_grad();loss.backward();opt.step()
                with torch.no_grad():
                    val=score(head(features[partition[1]]).softmax(-1),y[partition[1]])["log_loss"]
                    if val<best_loss:
                        best_loss=val;best=(epoch,{k:v.detach().clone() for k,v in head.state_dict().items()})
            head.load_state_dict(best[1])
            with torch.no_grad():
                pr=head(features[partition[2]]).softmax(-1);yt=y[partition[2]]
                losses[kind,seed]=-(yt*pr.clamp_min(1e-12).log()).sum(1).numpy()
                rows.append(dict(input=kind,seed=seed,epoch=best[0]+1,validation_log_loss=best_loss,
                                 parameters=sum(v.numel() for v in head.parameters()),test=score(pr,yt),
                                 nonempty_test=score(pr[yt[:,0]==0],yt[yt[:,0]==0])))
    # Use the same held-out games for both arms. First average predictions' losses across head seeds.
    ids=ds["games"][partition[2].numpy()];unique=np.unique(ids)
    deltas=[]
    for comparator in ("current_grave","blind"):
        per_row=np.mean([losses["public_deaths",s]-losses[comparator,s] for s in (41,73,107)],axis=0)
        totals=np.array([per_row[ids==i].sum() for i in unique]);ns=np.array([(ids==i).sum() for i in unique])
        gen=np.random.default_rng(61471);replicates=[]
        for _ in range(4000):
            chosen=gen.integers(0,len(unique),size=len(unique));replicates.append(float(totals[chosen].sum()/ns[chosen].sum()))
        deltas.append(dict(comparator=comparator,mean_delta=float(per_row.mean()),games=len(unique),
                           cluster_bootstrap_interval=np.quantile(replicates,[.025,.975]).tolist()))
    atomic_json(out,dict(frozen_checkpoint=sha(checkpoint),dataset=sha(data),examples=[int(s.sum()) for s in partition],paired_log_loss_difference=deltas,
              decision_bearing_games=[len(g) for g in groups],output_size=y.shape[1],rows=rows,
              split="By whole chance seeds / games, 60/20/20 across seven-by-seven matchups; development validation selected epoch.",
              aim="Supervised counterfactual rule forecast. The frozen PPO network is never updated; these are not game win rates."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--trials",type=int,default=30)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path);a=p.parse_args()
    if a.checkpoint:fit(a.data,a.checkpoint,a.out)
    else:generate(a.data,a.trials)
