"""Matched recurrent history readouts versus an explicit public rule statistic."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from runtime import sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


class Stream(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.identity=nn.Embedding(classes+2,24)
        self.memory=nn.GRU(24,48,batch_first=True)
        self.readout=nn.Linear(48,classes)

    def forward(self,events,lengths):
        steps=self.identity(events[:,:lengths.max()])
        outputs,_=self.memory(steps)
        return self.readout(outputs[torch.arange(len(lengths)),lengths-1])


class Registered(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.identity=nn.Parameter(torch.empty(classes,24))
        nn.init.normal_(self.identity,std=.20)
        self.readout=nn.Sequential(nn.Linear(25,96),nn.Tanh(),nn.Linear(96,classes))

    def forward(self,counts,_):
        total=counts.sum(1,keepdim=True)
        pooled=(counts@self.identity)/total.clamp_min(1).sqrt()
        return self.readout(torch.cat([pooled,total.log1p()],1))


def measures(p,y):
    kloss=-(y*p.clamp_min(1e-12).log()).sum(1)
    return {"ce":kloss,"tv":(p-y).abs().sum(1)/2,"brier":(p-y).square().sum(1)}


def rule(counts,cost):
    eligible=counts>0
    best=torch.where(eligible,cost[None,:],-1).max(1,keepdim=True).values
    selected=counts*(cost[None,:]==best)
    selected[:,0]=(best[:,0]<0)
    return selected/selected.sum(1,keepdim=True)


def paired(diff,groups):
    keys=np.unique(groups);sums=np.array([diff[groups==k].sum() for k in keys]);n=np.array([(groups==k).sum() for k in keys])
    rng=np.random.default_rng(140149);ix=rng.integers(0,len(keys),(3000,len(keys)))
    ci=np.quantile(sums[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist()
    return dict(difference=float(diff.mean()),paired_95=ci,games=len(keys),opportunities=len(groups))


def prediction(model,x,l,idx):
    with torch.no_grad():return torch.cat([model(x[b],l[b]).softmax(1) for b in idx.split(256)])


def run():
    torch.set_num_threads(2)
    bank=RAW/"recurrent-rule-bank.npz";b=np.load(bank);y=torch.from_numpy(b["y"]);classes=y.shape[1]
    splits=[torch.from_numpy(np.flatnonzero(b["split"]==k)) for k in range(3)]
    dev=splits[1];test=splits[2];target=y[test];groups=b["games"][test.numpy()]
    recent=torch.from_numpy(b["recent"].astype(np.int64));lens=torch.from_numpy(b["recent_lengths"].astype(np.int64))
    full=torch.from_numpy(b["full"].astype(np.int64));fl=torch.from_numpy(b["full_lengths"].astype(np.int64))
    cnt=torch.from_numpy(b["registered"].astype(np.float32));cost=torch.from_numpy(b["costs"]);laws=rule(cnt,cost)
    narrowed=torch.zeros_like(cnt)
    for j in range(recent.shape[1]):
        tok=recent[:,j];idx=torch.where((tok>=2)&(lens>j))[0];narrowed[idx,tok[idx]-2]+=1
    recent_laws=rule(narrowed,cost);stale=(recent_laws[test]-target).abs().sum(1)>1e-5
    sets={"all":torch.ones(len(test),dtype=torch.bool),"nonempty":target[:,0]==0,"recent_changes_rule":stale}
    results={};loss={};weights={}
    for arm,cls,x,l in (("recent24_GRU",Stream,recent,lens),("full_GRU",Stream,full,fl),("native_register_DeepSets",Registered,cnt,lens)):
        trials=[];ls=[]
        for seed in (217,607,907):
            torch.manual_seed(seed);net=cls(classes);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=1e-4)
            initial={k:v.detach().clone() for k,v in net.state_dict().items()}
            baseline=float(measures(prediction(net,x,l,dev),y[dev])["ce"].mean())
            best,best_epoch,state=baseline,0,initial;perm=torch.Generator().manual_seed(seed+11)
            for epoch in range(1,37):
                for it in splits[0][torch.randperm(len(splits[0]),generator=perm)].split(128):
                    logits=net(x[it],l[it]);ce=-(y[it]*logits.log_softmax(1)).sum(1).mean()
                    opt.zero_grad();ce.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                dev_ce=float(measures(prediction(net,x,l,dev),y[dev])["ce"].mean())
                if dev_ce<best:
                    best,best_epoch,state=dev_ce,epoch,copy.deepcopy(net.state_dict())
            net.load_state_dict(state);p=prediction(net,x,l,test);m=measures(p,target)
            ls.append(m["ce"].numpy());weights[(arm,seed)]=state
            trials.append(dict(seed=seed,selected_epoch=best_epoch,development_ce=best,parameters=sum(p.numel() for p in net.parameters()),
                               test={s:{a:float(t[mask].mean()) for a,t in m.items()} for s,mask in sets.items()}))
            print(arm,seed,best_epoch,trials[-1]["test"]["all"],flush=True)
        results[arm]=trials;loss[arm]=np.mean(ls,axis=0)
    oracle=measures(laws[test],target);entropy=-(target*target.clamp_min(1e-12).log()).sum(1)
    loss["native_register_exact"]=oracle["ce"].numpy()
    metrics={s:{k:float(v[mask].mean()) for k,v in oracle.items()} for s,mask in sets.items()}
    comparisons={}
    for a,ref in (("full_GRU","recent24_GRU"),("native_register_DeepSets","full_GRU"),("native_register_exact","full_GRU")):
        diff=loss[a]-loss[ref]
        comparisons[f"{a}_minus_{ref}"]={s:paired(diff[mask],groups[mask]) for s,mask in sets.items()}
    w=RAW/"recurrent-rule-readouts.pt";torch.save(weights,w)
    atomic_json(RAW/"recurrent-rule-results.json",dict(bank=sha(bank),weights=sha(w),torch=torch.__version__,splits=[len(s) for s in splits],
        heldout_games=len(np.unique(groups)),subsets={k:dict(rows=int(v.sum()),target_entropy=float(entropy[v].mean())) for k,v in sets.items()},
        learned=results,exact_register=metrics,paired_mean_seed_ce=comparisons,
        exact_rows_matching=int(torch.all(torch.isclose(laws[test],target,atol=1e-6),dim=1).sum()),
        scope="Rules research readout of actual legal opportunities. Exact is a zero-parameter public registered rule, CE includes intrinsic entropy of randomized card selection. Full vs recent GRU have identical parameters and seed. DeepSets has its own reported parameter count. Intervals resample held-out games, conditional on these three fit seeds. No neural-policy win rate is measured."))


if __name__=="__main__":run()
