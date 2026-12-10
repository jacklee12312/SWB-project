"""Exercise normal train/resume/frozen-eval paths for the optional v7 input."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from evaluate import load_weights,observation_width
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
PARENT=next(RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt"))


def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main(mode_name="recipe"):
    torch.set_num_threads(1);native=load_engine()
    if mode_name=="recipe":
        width=3060;option="--recipe-memory"
        assert native.OBS_V7_SIZE==width
        with np.load(RAW/"recipe-puzzles-heldout.npz") as data:pair=torch.from_numpy(data["obs"][:2].copy())
    else:
        from public_clock_decision import build
        width=3172;option="--board-clock"
        assert native.OBS_V8_SIZE==width
        worlds,_=build(native,738500,True,spend=True)
        pair=torch.from_numpy(np.stack([np.frombuffer(g.observation_v8(),np.uint8) for g in worlds]))
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    result={}
    with tempfile.TemporaryDirectory(prefix="swb-recipe-policy-") as td:
        base=Path(td)
        for mode in ("masked","visible"):
            common=["train.py","--device","cpu","--size","small","--deck-view","remaining",option,mode,
                "--envs",4,"--horizon",4,"--minibatch",16,"--epochs",2,"--seed",1441,"--threads",1,"--torch-threads",1,
                "--save-every",2,"--warmup",0,"--log-every",1,"--checkpoint"]
            full=base/(mode+"-full");part=base/(mode+"-part");res=base/(mode+"-resumed")
            for dest,n,initial in ((full,3,["--initialize-base",PARENT]),(part,1,["--initialize-base",PARENT]),(res,2,["--resume",part/"update-0000001.pt"])):
                subprocess.run([sys.executable,"-B",*map(str,common+["--out",dest,"--updates",n]+initial)],check=True,cwd=LAB)
            end="update-0000003.pt"
            a,b=[torch.load(d/end,map_location="cpu",weights_only=False) for d in (full,res)]
            for k in ("spec","model","optimizer","env","torch_cpu","pool","optimizer_steps"):assert same(a[k],b[k]),(mode,k)
            assert a["optimizer_steps"]==6
            m,u=load_weights(res/end,printed,"cpu")
            assert u==3 and observation_width(m)==width
            with torch.no_grad():
                x,v=m(pair);assert x.shape==(2,112) and v.shape==(2,) and torch.isfinite(x).all()
                if mode=="masked":torch.testing.assert_close(x[0],x[1],atol=1e-5,rtol=0)
            result[mode]=dict(parameters_equal=len(a["model"]),optimizer_steps=6,observed_width=width,restored_env=b["env"]["digest"])
            del m,a,b
    atomic_json(RAW/f"{mode_name}-policy-qualification.json",dict(complete=True,tests=result,parent=sha(PARENT),binding=sha(native.__file__),
        scope=f"Three continuous Small PPO updates versus 1+2 restored updates on CPU, with all optimizer tensors, model state, RNG, historical pool and reconstructed environment equal; frozen evaluation reads the {width}-byte input. Positive-input supervised learnability is evaluated separately."))


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("recipe","board-clock"),default="recipe")
    main(ap.parse_args().mode)
