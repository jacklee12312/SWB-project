"""Learn a public end-of-turn outcome model on fresh, all-keep, frozen-policy games."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiment import Player, collect, jobs_for, save_json
from runtime import core_root, sha

ROOT=Path(__file__).resolve().parent
def features(o):
    # Only the acting player's packed observation immediately before End Turn.
    # Board entity/card IDs are used only to identify occupied slots.
    parts=[o[:32].astype(np.float32),o[816:832].astype(np.float32)]
    for pos in (816,817):parts.append(np.eye(9,dtype=np.float32)[min(int(o[pos]),8)])
    for zone in (o[104:164],o[164:224]):
        b=zone.reshape(5,12).astype(np.int16)
        unit=((b[:,0]!=0)|(b[:,1]!=0)) & (b[:,10]==0)
        u=b[unit]
        attack=u[:,2];health=u[:,3]
        summary=[len(u),sum(b[:,10]>0),attack.sum(),health.sum(),max(attack,default=0),max(health,default=0)]
        summary+= [np.count_nonzero(u[:,5]&(1<<j)) for j in range(8)]
        summary+= [np.count_nonzero(u[:,7]&(1<<j)) for j in (2,3,4,5,7)]
        parts.append(np.array(summary,np.float32))
    hand=o[32:104].reshape(9,8)
    cards=hand[(hand[:,0]!=0)|(hand[:,1]!=0)]
    parts.append(np.bincount(np.minimum(cards[:,2],8),minlength=9).astype(np.float32))
    parts.append(np.asarray([np.sum(cards[:,5]&1>0),np.sum(cards[:,5]&2>0),np.sum(cards[:,5]&4>0)],np.float32))
    return np.concatenate(parts)

class PublicEndValue:
    def __init__(self,path):
        with np.load(path) as f:
            self.model={k:f[k] for k in f.files}
    def predict(self,x):
        p=self.model
        h=(x-p["mean"])/p["scale"]
        for i in (0,2):
            h=np.maximum(0,h@p[f"w{i}"].T+p[f"b{i}"])
        z=np.clip(h@p["w4"].T+p["b4"],-25,25)
        return (2/(1+np.exp(-z))-1).reshape(-1)

def create(args):
    args.out.mkdir(parents=True,exist_ok=True)
    player=Player(args.parent,args.device,False)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    for rep in range(args.rounds):
        dest=args.out/f"batch-{rep:03d}.npz"
        if dest.exists():continue
        jobs=jobs_for(len(decks),512340000,49,rep*49)
        examples=[]
        def callback(i,p,o):examples.append((i,p,features(o)))
        _,games,_,seconds=collect([player,player],["action","action"],jobs,decks,True,937733,{},False,on_end=callback)
        x=[];y=[];ids=[]
        for i,p,row in examples:
            win=games[i]["winner"]
            if win not in (0,1):continue
            x.append(row);y.append(int(win==p));ids.append(jobs[i][2])
        temp=dest.with_suffix(".writing.npz")
        np.savez_compressed(temp,x=np.stack(x),y=np.array(y,np.uint8),ids=np.array(ids,np.int64))
        temp.replace(dest)
        print(rep,len(x),len(set(ids)),round(seconds,1),flush=True)
    save_json(args.out/"bank.json",dict(complete=True,dealt_games=args.rounds*49,parent_sha=sha(args.parent),source="natural all-keep self-play, stochastic frozen 10M, before End Turn; unique game splits"))

def array_split(files):
    xs=[];ys=[];ids=[]
    for f in files:
        with np.load(f) as p:
            xs.append(p["x"]);ys.append(p["y"]);ids.append(p["ids"])
    return np.concatenate(xs),np.concatenate(ys).astype(np.float32),np.concatenate(ids)

def auc(y,p):
    # Average ranks handle ties in small synthetic checks.
    values,inv,counts=np.unique(p,return_inverse=True,return_counts=True)
    ranks=np.cumsum(counts)-(counts-1)/2
    n=int(y.sum())
    return float((ranks[inv][y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))

def fit(args):
    files=sorted(args.out.glob("batch-*.npz"))[:args.rounds]
    at,bt=len(files)*2//3,len(files)*5//6
    if at<4 or bt==len(files):raise ValueError("Insufficient disjoint game batches")
    sets=[array_split(fs) for fs in (files[:at],files[at:bt],files[bt:])]
    assert not set(sets[0][2]) & (set(sets[1][2])|set(sets[2][2]))
    assert not set(sets[1][2]) & set(sets[2][2])
    mean=sets[0][0].mean(0);scale=sets[0][0].std(0).clip(.25)
    def tensors(data):
        x,y,ids=data
        _,ii,counts=np.unique(ids,return_inverse=True,return_counts=True)
        w=1/counts[ii];w=w/w.mean()
        return torch.from_numpy((x-mean)/scale),torch.from_numpy(y),torch.tensor(w,dtype=torch.float32)
    train,dev,test=map(tensors,sets)
    torch.manual_seed(191227);torch.set_num_threads(2)
    net=nn.Sequential(nn.Linear(len(mean),64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.015)
    best=1.;best_state=None
    for epoch in range(28):
        for ids in torch.randperm(len(train[1])).split(256):
            z=net(train[0][ids]).ravel()
            loss=nn.functional.binary_cross_entropy_with_logits(z,train[1][ids],weight=train[2][ids])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            brier=((net(dev[0]).ravel().sigmoid()-dev[1]).square()*dev[2]).mean().item()
        if brier<best:
            best=brier;best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(best_state)
    weights={"mean":mean,"scale":scale}
    for i in (0,2,4):
        weights["w"+str(i)]=net[i].weight.detach().numpy()
        weights["b"+str(i)]=net[i].bias.detach().numpy()
    path=args.out/"value.npz"
    np.savez_compressed(path,**weights)
    model=PublicEndValue(path)
    summary={}
    for name,(xx,yy,gg),(xt,yt,wt) in zip(("train","validation","test"),sets,(train,dev,test)):
        p=(model.predict(xx)+1)/2
        torchprob=net(xt).detach().ravel().sigmoid().numpy()
        assert np.max(abs(torchprob-p))<2e-5
        summary[name]=dict(games=len(np.unique(gg)),turns=len(yy),auc=auc(yy,p),
                           brier=float(np.average((p-yy)**2,weights=wt.numpy())),constant_brier=.25)
    save_json(args.out/"fit.json",dict(scores=summary,sha256=sha(path),feature_count=len(mean),selected_by="validation Brier, equal total weight per game"))
    print(summary)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["create","fit"])
    p.add_argument("--parent",type=Path,default=ROOT/"raw/parent.pt")
    p.add_argument("--out",type=Path,default=ROOT/"raw/end-critic")
    p.add_argument("--device",default="cuda");p.add_argument("--rounds",type=int,default=36)
    a=p.parse_args()
    torch.set_num_threads(2)
    (create if a.task=="create" else fit)(a)

