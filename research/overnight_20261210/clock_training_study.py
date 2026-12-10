"""Run the matched local discount-clock study after both fusion seeds have durable weights."""
from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import torch

from future_rules import study_core
from runtime import sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:14:00+08:00").timestamp()
PARENT=next(RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt"))
UPDATES=512
SEED=491
OPPORTUNITY=28701281


def execute(args,log,deadline=END):
    if time.time()>deadline-10:return False
    with log.open("a",encoding="utf8") as stream:
        try:
            trial=subprocess.run([sys.executable,"-B",*map(str,args)],cwd=LAB,env=os.environ,stdout=stream,stderr=subprocess.STDOUT,timeout=max(5,deadline-time.time()))
        except subprocess.TimeoutExpired:return False
    return trial.returncode==0


def prepare():
    os.environ["SWB_CORE_ROOT"]=str(study_core(RAW))
    return ["train.py","--size","small","--deck-view","remaining","--seed",SEED,"--epochs",2,"--warmup",0,"--checkpoint","--log-every",16]


def qualify():
    common=prepare()+["--device","cpu","--envs",4,"--threads",1,"--torch-threads",1,"--horizon",4,"--minibatch",16,"--save-every",1]
    result={}
    with tempfile.TemporaryDirectory(prefix="swb-clock-qualify-") as tmp:
        folder=Path(tmp)
        for clock in ("command","turn"):
            args=common+["--discount-clock",clock]
            full=folder/(clock+"-full");split=folder/(clock+"-split");restored=folder/(clock+"-restored")
            for dest,args2 in ((full,["--updates",3,"--initialize-base",PARENT]),(split,["--updates",1,"--initialize-base",PARENT]),
                               (restored,["--updates",2,"--resume",split/"update-0000001.pt"])):
                assert execute([*args,"--out",dest,*args2],RAW/"clock-qualification.log")
            a,b=[torch.load(d/"update-0000003.pt",map_location="cpu",weights_only=False) for d in (full,restored)]
            assert a["spec"]==b["spec"] and a["env"]==b["env"] and a["optimizer_steps"]==b["optimizer_steps"]==6
            assert all(torch.equal(x,b["model"][k]) for k,x in a["model"].items())
            assert torch.equal(a["torch_cpu"],b["torch_cpu"])
            result[clock]=dict(parameters_equal=len(a["model"]),optimizer_steps=a["optimizer_steps"],restored_env=a["env"]["digest"],contract=a["spec"])
    atomic_json(RAW/"clock-qualification.json",dict(complete=True,parent=sha(PARENT),results=result))


def train():
    args=prepare();q=RAW/"clock-qualification.json"
    if not q.is_file() or not json.loads(q.read_bytes())["complete"]:raise RuntimeError("Local training contract is incomplete")
    design=dict(initial_weights=sha(PARENT),seed=SEED,maximum_decisions_per_arm=UPDATES*1024,allowed_updates=[512,384,256],
        gamma=.99,lambda_per_command=.95,control="gamma per engine decision",treatment="gamma only on observed new turn; terminal transitions remove every bootstrap",
        held_constant="native rules64; fresh identical AdamW and game states, raw full legal support, shared policy and value encoding, PPO and historical opponent pool",
        primary="448 games comparing turn-arm directly with command-arm under greedy full legal masks, shared fixed opportunities",
        secondary="224 paired games vs fixed board for each checkpoint, report both per-command and per-turn target errors on the same frozen behavioral bank",
        evaluation_seed=OPPORTUNITY,cost="local RTX 3050, requires both completed fusion-study seeds and at least one measured paired training window")
    atomic_json(RAW/"clock-study-design.json",design)
    for seed in (191,307):
        for mode in ("control","guarded"):
            expected=RAW/f"fusion-ppo-{seed}-{mode}"/"update-0000256.pt"
            while not expected.is_file():
                if time.time()>END-3600:return
                time.sleep(45)
    # Decide once, before either arm, using durations of complete local runs with identical PPO geometry.
    logs=list(RAW.glob("fusion-ppo-*-*/summary.json"))
    rates=[json.loads(p.read_bytes())["full_ppo_decisions_per_s"] for p in logs]
    duration=END-time.time()
    target=next((u for u in design["allowed_updates"] if 1.12*2*u*1024/min(rates)+900<=duration),None)
    if target is None:
        atomic_json(RAW/"clock-study-admission.json",dict(admitted=False,remaining_s=duration,reference_rates=rates));return
    atomic_json(RAW/"clock-study-admission.json",dict(admitted=True,remaining_s=duration,selected_updates=target,reference_rates=rates))
    for mode in ("command","turn"):
        dest=RAW/("clock-ppo-"+mode)
        if (dest/f"update-{target:07d}.pt").is_file():continue
        init=["--initialize-base",PARENT];remaining=target
        if (dest/"latest.json").is_file():
            last=json.loads((dest/"latest.json").read_bytes());init=["--resume",dest/last["path"]];remaining-=last["update"]
        success=execute([*args,"--discount-clock",mode,"--device","cuda","--envs",64,"--horizon",16,"--threads",4,"--minibatch",128,
                     "--precision","fp16","--updates",remaining,"--opponent-fraction",.2,"--snapshot-every",64,"--history-pool",2,
                     "--out",dest,"--save-every",128,"--max-seconds",max(1,int(END-time.time()-90)),*init],RAW/(dest.name+".log"))
        if not success or not (dest/f"update-{target:07d}.pt").is_file():return


def arena():
    prepare()
    admission=RAW/"clock-study-admission.json"
    while not admission.is_file():
        if time.time()>END-360:return
        time.sleep(40)
    decision=json.loads(admission.read_bytes())
    if not decision["admitted"]:return
    target=decision["selected_updates"]
    weights={mode:RAW/("clock-ppo-"+mode)/f"update-{target:07d}.pt" for mode in ("turn","command")}
    while not all(p.is_file() for p in weights.values()):
        if time.time()>END-360:return
        time.sleep(40)
    for name,model,opponent,count in (("turn-vs-command",weights["turn"],weights["command"],8),
                                     ("command-vs-board",weights["command"],"board",4),("turn-vs-board",weights["turn"],"board",4)):
        dest=RAW/("clock-"+name+".json")
        if dest.is_file():continue
        if not execute(["evaluate.py","--checkpoint",model,"--opponent",opponent,"--seed",OPPORTUNITY,"--seeds",count,
                        "--device","cpu","--batch",56,"--threads",2,"--out",dest],dest.with_suffix(".log")):return


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("qualify","train","arena"));a=ap.parse_args()
    {"qualify":qualify,"train":train,"arena":arena}[a.stage]()
