"""Evaluate whether an entitled opening logit anchors PPO hidden-archetype beliefs under controlled priors."""
import json
from pathlib import Path
import numpy as np
import torch
from archetype_belief import complete
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def prepare(name,model):
    f=RAW/f"archetype-{name}.npz"
    with np.load(f) as bank:ds={k:bank[k] for k in ("obs","stage","deck","roll","group")}
    keep=complete(ds);observed=ds["obs"][keep];d={k:v[keep] for k,v in ds.items() if k!="obs"};logits=[]
    with torch.inference_mode():
        for block in np.array_split(observed,max(1,(len(observed)+95)//96)):
            _,_,a=model.forward_with_belief(torch.from_numpy(block[:,:observation_width(model)]))
            logits.append(a.cpu().numpy().reshape(-1))
    z=np.concatenate(logits).astype(float);start=np.full(int(d["group"].max())+1,np.nan)
    for g in np.unique(d["group"]):
        ids=np.flatnonzero((d["group"]==g)&(d["stage"]==0))
        assert len(ids)==2 and np.array_equal(observed[ids[0]],observed[ids[1]])
        assert abs(z[ids[0]]-z[ids[1]])<4e-6
        start[g]=z[ids].mean()
    d["logits"]=z;d["centered"]=z-start[d["group"]];d["centered"][d["stage"]==0]=0.
    return d


def platt(d):
    use=(d["stage"]>0)&(d["roll"]%4!=3);x=torch.tensor(d["centered"][use]);y=torch.tensor(d["deck"][use],dtype=torch.float64)
    raw=torch.zeros(2,dtype=torch.float64,requires_grad=True);opt=torch.optim.LBFGS([raw],max_iter=55,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();v=raw[0].exp()*x+raw[1]
        loss=torch.nn.functional.binary_cross_entropy_with_logits(v,y)+.001*raw.square().sum()
        loss.backward();return loss
    opt.step(closure)
    return float(raw[0].detach().exp()),float(raw[1].detach())


def estimate(d,devfit,prior):
    selected=d["roll"]%4==3
    y=d["deck"][selected];stage=d["stage"][selected];group=d["group"][selected]
    scores=d["logits"][selected];center=d["centered"][selected];slope,offset=devfit
    logodds=np.log(prior/(1-prior));w=np.where(y==1,prior,1-prior)
    models={"prior":np.zeros_like(scores),"raw":scores,"centered":center,"calibrated":np.where(stage==0,0,slope*center+offset)}
    loss={}
    for k,z in models.items():
        z=z+logodds;p=1/(1+np.exp(-z));loss[k]={"brier":(p-y)**2,"nll":np.logaddexp(0,z)-y*z}
    out={}
    for key,mask in (("opening",stage==0),("later",stage>0)):
        gg=group[mask];wt=w[mask];groups,inv=np.unique(gg,return_inverse=True)
        totals=np.bincount(inv,weights=wt);gen=np.random.default_rng(19937);sample=gen.integers(len(groups),size=(2000,len(groups)))
        def paired(metric,a,b):
            dx=loss[a][metric][mask]-loss[b][metric][mask];num=np.bincount(inv,weights=wt*dx)
            return dict(delta=float(num.sum()/totals.sum()),paired_95=np.quantile(num[sample].sum(1)/totals[sample].sum(1),[.025,.975]).tolist())
        out[key]=dict(rows=int(mask.sum()),groups=len(groups),
            metrics={k:{m:float(np.average(a[mask],weights=wt)) for m,a in item.items()} for k,item in loss.items()},
            centered_minus_raw_brier=paired("brier","centered","raw"),calibrated_minus_raw_nll=paired("nll","calibrated","raw"))
        if key=="opening":assert abs(out[key]["metrics"]["centered"]["brier"]-prior*(1-prior))<1e-12
    return out


def run():
    torch.set_num_threads(2);root=core_root();cp,=RAW.glob("swb-research-*/results/belief-learned/update-0000128.pt")
    model,_=load_weights(cp,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
    banks={k:prepare(k,model) for k in ("uniform","board")}
    fits={k:platt(d) for k,d in banks.items()};results={}
    for train,params in fits.items():
        for name,d in banks.items():
            results[train+"_to_"+name]={str(pi):estimate(d,params,pi) for pi in (.1,.5,.9)}
    atomic_json(RAW/"auxiliary-prior-calibration.json",dict(checkpoint=sha(cp),fits=fits,results=results,
        sources={k:sha(RAW/f"archetype-{k}.npz") for k in banks},scope="Same paired, group-complete hypothetical archetypes, prior controlled explicitly by reweighting. Per-observer own opening logit only for centering. Positive calibration slope and intercept fitted on disjoint opportunity seeds. Metrics and grouped paired intervals measured offline on the trained auxiliary scalar; actor actions are not affected."))


if __name__=="__main__":run()
