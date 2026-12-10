"""Measure the incremental value of chronological public enemy plays for hidden-hand forecasting."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from residual_hand_forecast import bootstrap,design,fit_prior,read
from runtime import sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
BEHAVIORS=("board","uniform","small4m")
ARMS=("counts","sorted","ordered")
SEEDS=(317,619)


def sequences(tokens,lengths,arm):
    if arm=="counts":return torch.zeros((len(tokens),1),dtype=torch.long),torch.ones_like(lengths)
    if arm=="ordered":return tokens,lengths
    if arm!="sorted":raise ValueError(arm)
    valid=torch.arange(tokens.shape[1])[None,:]<lengths[:,None]
    canonical=tokens.masked_fill(~valid,10000).sort(1).values.masked_fill(~valid,0)
    return canonical,lengths


class Readout(nn.Module):
    def __init__(self,width,classes):
        super().__init__()
        self.cards=nn.Embedding(classes+1,16)
        self.recurrent=nn.GRU(16,24,batch_first=True)
        self.context=nn.Linear(width,64)
        self.readout=nn.Sequential(nn.Linear(88,64),nn.Tanh(),nn.Linear(64,classes))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x,events,n,base):
        packed=nn.utils.rnn.pack_padded_sequence(self.cards(events[:,:n.max()]),n,batch_first=True,enforce_sorted=False)
        _,mem=self.recurrent(packed)
        return base+self.readout(torch.cat([self.context(x).tanh(),mem[0]],1))


def one_set(tag):
    p=RAW/f"residual-hand-{tag}.npz";s=RAW/f"play-sequences-{tag}.npz";data=read(p);ordered=read(s)
    assert str(ordered["original"])==sha(p)
    return dict(data=data,x=design(data,"history"),y=torch.tensor(data["label"],dtype=torch.float32),
                seq=torch.tensor(ordered["tokens"],dtype=torch.long),n=torch.tensor(ordered["lengths"],dtype=torch.long))


@torch.no_grad()
def losses(net,item,idx,arm):
    x,base,y=item["x"],item["base"],item["y"];seq,n=item[arm];loss=[]
    for i in idx.split(256):
        lp=net(x[i],seq[i],n[i],base[i]).log_softmax(1)
        loss.append(-(lp*y[i]).sum(1))
    return torch.cat(loss).numpy()


def fit(train_behavior,sets):
    source=sets[train_behavior];d=source["data"];roll=d["roll"]
    train=torch.tensor(np.flatnonzero(roll%5<3));dev=torch.tensor(np.flatnonzero(roll%5==3))
    mean=source["x"][train].mean(0);scale=source["x"][train].std(0).clip(.35,None)
    prior=fit_prior(d,roll%5<3)
    processed={};tests={}
    for name,it in sets.items():
        data=it["data"];tests[name]=torch.tensor(np.flatnonzero(data["roll"]%5==4) if name!="small4m" else np.arange(len(data["roll"])))
        assert not set(d["seed"][train]).intersection(data["seed"][tests[name]])
        processed[name]=dict(x=torch.tensor(((it["x"]-mean)/scale).clip(-10,10)),y=it["y"],
            base=torch.tensor(np.log(prior[data["classes"][:,1]]),dtype=torch.float32))
        for arm in ARMS:processed[name][arm]=sequences(it["seq"],it["n"],arm)
    ds=processed[train_behavior];y=ds["y"];records={};kept_weights={}
    held_loss={k:{} for k in sets};mass_dev=float(y[dev].sum())
    for arm in ARMS:
        rows=[];aggregate={k:[] for k in sets}
        for seed in SEEDS:
            torch.manual_seed(seed);model=Readout(ds["x"].shape[1],y.shape[1])
            opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
            rng=torch.Generator().manual_seed(seed+11);seq,n=ds[arm];best=float("inf");best_epoch=0
            for epoch in range(1,21):
                for i in train[torch.randperm(len(train),generator=rng)].split(256):
                    lp=model(ds["x"][i],seq[i],n[i],ds["base"][i]).log_softmax(1)
                    loss=-(y[i]*lp).sum()/y[i].sum().clamp_min(1)
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                candidate=float(losses(model,ds,dev,arm).sum()/mass_dev)
                if candidate<best:best=candidate;best_epoch=epoch;weights=copy.deepcopy(model.state_dict())
            model.load_state_dict(weights);kept_weights[(arm,seed)]=weights
            hv={}
            for name,target in processed.items():
                idx=tests[name];ll=losses(model,target,idx,arm);aggregate[name].append(ll)
                hv[name]=float(ll.sum()/target["y"][idx].sum().item())
            rows.append(dict(seed=seed,best_epoch=best_epoch,dev_nll=best,held_nll=hv,parameters=sum(p.numel() for p in model.parameters())))
            print(train_behavior,arm,seed,best_epoch,hv,flush=True)
        records[arm]=rows
        for name,all_loss in aggregate.items():held_loss[name][arm]=np.mean(all_loss,axis=0)
    summary={}
    for name,examples in sets.items():
        target=examples["data"];idx=tests[name].numpy();m=target["label"][idx].sum(1);collect={}
        for a,ref in (("ordered","sorted"),("ordered","counts"),("sorted","counts")):
            diff=held_loss[name][a]-held_loss[name][ref]
            collect[f"{a}_minus_{ref}"]=dict(delta=float(diff.sum()/m.sum()),
                                             paired_95=bootstrap(diff,m,target["match"][idx],target["seed"][idx]))
        summary[name]=dict(games=len(np.unique(target["seed"][idx])),rows=len(idx),unknown_slots=int(m.sum()),comparisons=collect,
            mean_nll={k:float(lossv.sum()/m.sum()) for k,lossv in held_loss[name].items()})
    weights_path=RAW/f"hidden-hand-sequence-{train_behavior}.pt"
    torch.save(dict(weights=kept_weights,mean=mean,scale=scale,prior=prior),weights_path)
    return dict(summary=summary,fits=records,weights=sha(weights_path))


def run():
    torch.set_num_threads(2);sets={k:one_set(k) for k in BEHAVIORS}
    result={}
    for name in ("board","uniform"):
        dest=RAW/f"hidden-hand-sequence-fit-{name}.json"
        if not dest.exists():atomic_json(dest,fit(name,sets))
        result[name]=json.loads(dest.read_bytes())
        atomic_json(RAW/"hidden-hand-sequence-results.json",dict(complete=len(result)==2,
            banks={k:json.loads((RAW/f"play-sequences-{k}.json").read_bytes()) for k in BEHAVIORS},trained=result,
            scope="Full public play counts, recent play counts, class, known hand, graveyard, board and numeric state are identical inputs to all arms. No concealed information enters the features. Unknown-slot per-card CE uses nats. Existing two scripted behavior banks share opening seeds, whole matches withheld from training for both. Small4M stochastic policy is entirely out of distribution. Ordered vs sorted isolates value available to these trained temporal encoders, not the optimal informational value of order."))


if __name__=="__main__":run()
