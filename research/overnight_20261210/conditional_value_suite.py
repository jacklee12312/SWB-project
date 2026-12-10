"""Controlled pairs with the same bounded input and different exact current-turn lethal values."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from model import card_features
from runtime import load_engine,core_root,sha
from train import atomic_json
from value_collision import turn_solutions

def make_position(core,victim,hp,seed,slot):
    filler=10002120;hand=[filler]*9;hand[slot]=10051310
    spec={"seed":seed,"turn":9,"me":{"class_id":5,"pp":10,"max_pp":10,"evo":0,"super_evo":0,
          "turns_started":5,"hp":7+seed%10,"hand":hand,"deck":[filler]*40,
          "board":[{"card":victim,"atk":1,"hp":1,"can_attack":True}]},
          "opp":{"class_id":2,"hp":hp,"deck":[filler]*40,"evo":0,"super_evo":0,
          "board":[{"card":filler,"atk":2,"hp":20}]}}
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True);g.step(11)
    for _ in range(64):g.step(0)
    assert g.decision_player==0 and not g.terminated
    return g

def generate(out):
    core=load_engine();records=[];cases=[]
    for si,candidate in enumerate((10021110,90051130,10421110,10712110,10942110,10941110,10051130)):
        for hp in (1,2,3):
            for variant in range(4):
                seed=2081+variant*617+si*17+hp;slot=(3*variant+hp+si)%9
                pair=[];group=[]
                for victim in (candidate,90021120):
                    g=make_position(core,victim,hp,seed,slot)
                    before=g.observation_v5();mask=g.mask()
                    # Fix the cast first to study its pending Mode choice directly.
                    g.step(1+slot);pending=g.observation_v5();mode_mask=g.mask()
                    solutions=turn_solutions(g,6)
                    winning_options=sorted({a[0] for a in solutions})
                    group.append((before,pending,mask,mode_mask))
                    pair.append(dict(victim=victim,winning_options=winning_options))
                if not pair[0]["winning_options"] or pair[1]["winning_options"]:continue
                assert group[0][0][:2816]==group[1][0][:2816] and group[0][1][:2816]==group[1][1][:2816]
                assert group[0][2:]==group[1][2:] and group[0][0]!=group[1][0]
                records.append(dict(storm=candidate,hp=hp,variant=variant,seed=seed,slot=slot,pair=pair))
                cases.extend(group)
    assert records
    arr=lambda col:np.stack([np.frombuffer(c[col],np.uint8) for c in cases])
    np.savez_compressed(out,before=arr(0),mode=arr(1),mask=arr(2),mode_mask=arr(3),records=np.array(json.dumps(records)))
    return len(records)

def score(data,checkpoint,out):
    ds=np.load(data);cases=json.loads(ds["records"].item());torch.set_num_threads(2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    model,update=load_weights(checkpoint,printed,"cpu");width=observation_width(model)
    if ds["before"].shape[1]<width:
        raise ValueError("Recorded inputs are narrower than the selected checkpoint")
    with torch.inference_mode():
        _,v=model(torch.from_numpy(ds["before"][:,:width].copy()))
        logits,w=model(torch.from_numpy(ds["mode"][:,:width].copy()))
        pr=logits.masked_fill(~torch.from_numpy(ds["mode_mask"]).bool(),-1e9).softmax(-1)
    details=[]
    for i,r in enumerate(cases):
        aa=r["pair"][0]["winning_options"];a,b=2*i,2*i+1
        diff=lambda t:float(t[a]-t[b])
        details.append(dict(**r,value_delta_before_cast=diff(v),value_delta_at_mode=diff(w),
                            probability_delta_for_storm_winning_mode=diff(pr[:,aa].sum(1)),
                            storm_mode_probability=float(pr[a,aa].sum()),vanilla_mode_probability=float(pr[b,aa].sum())))
    def mean(k):return float(np.mean([r[k] for r in details]))
    atomic_json(out,dict(checkpoint_sha=sha(checkpoint),dataset_sha=sha(data),update=update,pairs=len(cases),width=width,
               before_value_in_correct_order=sum(r["value_delta_before_cast"]>1e-6 for r in details),
               before_indistinguishable=sum(abs(r["value_delta_before_cast"])<=1e-6 for r in details),
               mean_before_value_delta=mean("value_delta_before_cast"),mean_conditional_mode_probability_delta=mean("probability_delta_for_storm_winning_mode"),
               scope="Single synthetic counterfactual family with shared layout; V predicts final match return, not the oracle's one-turn lethal label.",cases=details))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--checkpoint",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.checkpoint:score(a.data,a.checkpoint,a.out)
    else:print(generate(a.data))
