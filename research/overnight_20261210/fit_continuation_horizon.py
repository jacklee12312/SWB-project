"""Hold data, class weights and optimizer constant while comparing four- versus eight-command labels."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights
from fit_continuation_readouts import fit_head,prepare
from model import card_features
from runtime import core_root,sha
from tactical_overlay import TacticalOverlay
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    torch.manual_seed(9631);torch.set_num_threads(2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");parent,_=load_weights(ref,printed,"cpu")
    model=TacticalOverlay(parent).eval()
    datasets={};times={}
    for name in ("train","development","heldout"):
        original=prepare(name,model)
        timing=RAW/f"continuation-timing-{name}.npz";receipt=json.loads(timing.with_suffix(".json").read_bytes())
        assert sha(timing)==receipt["times_sha"] and receipt["original_eight_step_labels_exact"]
        with np.load(timing) as z:times[name]=torch.from_numpy(z["first_win_command"].copy())
        t=times[name];short=(t>0)&(t<=4)
        original["qstable"]=original["qstable"].bool()&short
        original["q"]=torch.where(original["mask"],short.to(torch.int8),-2)
        datasets[name]=original
    old=json.loads((RAW/"continuation-readout-evaluation.json").read_bytes());test=datasets["heldout"]
    # Reproduce the existing existence head exactly after extracting the common optimizer.
    epoch,curve,weights=fit_head(model,datasets["train"],datasets["development"],"existence")
    before=torch.load(RAW/"continuation-existence-readout.pt",map_location="cpu",weights_only=True)
    assert torch.equal(weights,before["readout"]) and curve==old["fit"]["existence"]["development_curve"]
    epoch,curve,weights=fit_head(model,datasets["train"],datasets["development"],"continuation")
    path=RAW/"continuation-four-readout.pt"
    torch.save(dict(readout=weights,epoch=epoch,parent_sha=sha(ref),kind="actual-four"),path)
    with torch.no_grad():
        model.readout.weight.copy_(torch.load(path,map_location="cpu",weights_only=True)["readout"])
        short_actions=(test["scores"]+model.delta(test["features"])).masked_fill(~test["mask"],-torch.inf).argmax(1)
    names=["parent","existence","continuation","actual_four"]
    picks=[[r["actions"][k] for k in names[:3]]+[int(a)] for r,a in zip(old["cases"],short_actions)]
    t=times["heldout"].numpy();summaries={};rs=np.arange(len(t))[:,None];p=np.asarray(picks)
    for h in (4,8):
        y=(t[rs,p]>0)&(t[rs,p]<=h)
        table=np.zeros((49,8,5))
        for i,c in enumerate(old["cases"]):
            table[c["own"]*7+c["opponent"],c["trial"]-36]+=[1,*y[i]]
        draw=np.random.default_rng(1241133).integers(0,8,(5000,49,8))
        s=table[np.arange(49)[None,:,None],draw].sum((1,2));delta={}
        for left,right in ((3,1),(3,2),(3,0)):
            d=(s[:,left+1]-s[:,right+1])/s[:,0]
            delta[names[left]+"_minus_"+names[right]]=dict(delta=float(y[:,left].mean()-y[:,right].mean()),paired_95=np.quantile(d,[.025,.975]).tolist())
        summaries[h]=dict(wins=dict(zip(names,map(int,y.sum(0)))),roots=len(t),deltas=delta)
    assert all(summaries[8]["wins"][k]==old["summary"]["all"]["wins"][k] for k in names[:3])
    atomic_json(RAW/"continuation-horizon-control.json",dict(parent=sha(ref),new_head=sha(path),chosen_epoch=epoch,
        reproduced_existence_weights_and_dev_curve=True,development_curve=curve,summary=summaries,
        original_eight_step_totals_reproduced=True,
        decisions=[dict(seed=c["seed"],behavior=c["behavior"],actions=act) for c,act in zip(old["cases"],picks)],
        scope="Exploratory after the preregistered two-head test. The actual-four teacher and four-step existence teacher now have the same command horizon, count terminal END wins, and use the same original recoverability weights for every training/development root. The same 254 held-out roots are scored at both four and eight commands; no new independent confirmation is implied."))


if __name__=="__main__":run()
