"""Exact query-law comparison of four encoders on the frozen supervised test partition."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from runtime import core_root
from train import atomic_json

def main(dataset,out):
    ds=np.load(dataset);rows=np.flatnonzero(ds["split"]==2)
    observations,ceilings,labels=ds["obs"],ds["ceiling"],ds["labels"]
    cards=json.loads((core_root()/"data/bundle.json").read_bytes())["cards"]
    costs={i+1:c["cost"] for i,c in enumerate(cards) if c["card_type"]=="随从" and c["cost"] is not None}
    vocab=ds["vocab"];to_col={card:i for i,card in enumerate(vocab)}
    metrics={}
    for method in ("current_grave_untyped","current_grave_typed","public_deaths"):
        diff=[];tv=[];flag=0
        for ix in rows:
            x=observations[ix].astype(np.int64);limit=ceilings[ix]
            if method=="public_deaths":
                t=x[2822:2886].reshape(16,4)
                pool={a+256*b:n+256*m for a,b,n,m in t if a or b}
                flag+=int(x[2816]!=1 or np.any(x[2817:2822]!=0))
            else:
                t=x[304:400].reshape(32,3)
                pool=Counter(a+256*b for a,b,f in t if f&32 and (method=="current_grave_untyped" or 2<=f%8<=4))
            eligible={k:v for k,v in pool.items() if k in costs and costs[k]<=limit}
            high=max((costs[k] for k in eligible),default=-1)
            eligible={k:v for k,v in eligible.items() if costs[k]==high} or {0:1}
            q=np.zeros(len(vocab),np.float64)
            for k,v in eligible.items():q[to_col[k]]=v/sum(eligible.values())
            delta=float(np.abs(q-labels[ix]).sum()/2);diff.append(delta>1e-6);tv.append(delta)
        metrics[method]=dict(queries=len(rows),mismatch=sum(diff),mean_tv=np.mean(tv),partial_sidecar=flag if method=="public_deaths" else None)
    atomic_json(out,dict(metrics=metrics,split="Same holdout game ids as rule_probe",target="Full-history conditional identity probabilities"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();main(a.data,a.out)
