"""A two-seed local experiment on whether avoiding confirmed menu repeats changes PPO learning."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from future_rules import study_core
from runtime import sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
PARENT=RAW/"swb-research-1209-151913/results/scale-learn/update-0000512.pt"
SEEDS=(191,307)
MODES=("control","guarded")
END=datetime.fromisoformat("2026-12-10T08:13:00+08:00").timestamp()
TARGET=256
EVAL_SEED=28681193


def folder(seed,mode):
    return RAW/f"fusion-ppo-{seed}-{mode}"


def run(args,log):
    if time.time()>END:return False
    with log.open("a",encoding="utf8") as f:
        res=subprocess.run([sys.executable,"-B",*map(str,args)],cwd=LAB,stdout=f,stderr=subprocess.STDOUT)
    return res.returncode==0


def train():
    design=dict(seeds=SEEDS,order=[list(MODES),list(reversed(MODES))],base_sha=sha(PARENT),
        decisions_per_arm=TARGET*1024,primary=f"448 greedy head-to-head games per training seed, raw legal masks for both, evaluation seed {EVAL_SEED}",
        secondary="224 games against the fixed board policy for each checkpoint, same opportunity seeds. Signed sparse rewards and two PPO epochs. Report game return, command budget, repeated starts and truncations. Training-seed uncertainty is larger than the within-seed arena interval.",
        optimizer="new AdamW for both, lr 1e-4. Full v6 return and raw mask gate the sampling support; both models consume the same v4b field projection. Value head has no extra filter-state input.",
        rules=study_core(RAW).name)
    atomic_json(RAW/"fusion-ppo-design.json",design)
    for j,seed in enumerate(SEEDS):
        for mode in (MODES if j==0 else reversed(MODES)):
            out=folder(seed,mode)
            if (out/f"update-{TARGET:07d}.pt").exists():continue
            args=["train.py","--size","small","--deck-view","remaining","--fusion-workflow",mode,"--envs",64,"--horizon",16,
                "--threads",4,"--minibatch",128,"--epochs",2,"--precision","fp16","--seed",seed,"--warmup",0,"--checkpoint",
                "--save-every",128,"--opponent-fraction",.2,"--snapshot-every",64,"--history-pool",2,"--log-every",16,"--out",out]
            latest=out/"latest.json";done=0
            if latest.exists():
                previous=json.loads(latest.read_bytes());done=previous["update"];args+=["--resume",out/previous["path"]]
            else:args+=["--initialize-base",PARENT]
            if time.time()>END-300:return
            if not run(args+["--updates",TARGET-done,"--max-seconds",max(1,int(END-time.time()-30))],RAW/f"{out.name}.log"):return
            if not (out/f"update-{TARGET:07d}.pt").exists():return


def evaluate():
    for seed in SEEDS:
        control,guarded=[folder(seed,m)/f"update-{TARGET:07d}.pt" for m in MODES]
        while not (control.exists() and guarded.exists()):
            if time.time()>END-360:return
            time.sleep(30)
        for case,model,opponent,repeats in (("direct",guarded,control,8),("control-board",control,"board",4),("guarded-board",guarded,"board",4)):
            prefix=f"fusion-ppo-{seed}-{case}";out=RAW/(prefix+".json")
            if out.exists():continue
            if not run(["evaluate.py","--device","cpu","--threads",2,"--batch",56,"--checkpoint",model,"--opponent",opponent,
                        "--seeds",repeats,"--seed",EVAL_SEED,"--out",out],RAW/(prefix+".log")):return


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=("train","evaluate"));a=ap.parse_args()
    os.environ["SWB_CORE_ROOT"]=str(study_core(RAW))
    (train if a.stage=="train" else evaluate)()
