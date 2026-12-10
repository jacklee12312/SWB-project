"""Run a bounded production-batch PPO qualification with the accepted observer-phase fix."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from runtime import sha
from train import atomic_json,clock

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:21:00+08:00").timestamp()


def main():
    root=RAW/"pov91-runtime";profile=json.loads((RAW/"board-clock-ppo-profile.json").read_bytes())
    restored=json.loads((RAW/"cross-gpu-restoration.json").read_bytes())
    qualified=json.loads((RAW/"pov91-validation.json").read_bytes())
    assert profile["complete_pairs"]==4 and restored["complete"] and qualified["complete"]
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    models=[(1531,"none"),(1531,"visible"),(2203,"visible"),(2203,"none")]
    plan=dict(registered=clock(),parent=sha(parent),native=qualified["binding"],hardware="RTX 3050 4GB Laptop, local",
              schedule=models,envs=512,horizon=16,minibatch=512,epochs=2,total_updates=3,warmup=1,precision="fp16",
              question="Can the current accepted rules train real PPO from the 10M weights at original 512-environment batch size, using the existing 2816-byte model input or the trainable 3172-byte public clock input? Compare paired complete PPO time at the production batch size, after the first warmup update. Fresh game roots, sparse rewards, new optimizer, own source fingerprint. No claim of strength from three updates.")
    path=RAW/"current-batch-design.json";atomic_json(path,plan)
    details=[]
    for seed,mode in models:
        if END-time.time()<190:break
        dest=RAW/f"current-batch-{seed}-{mode}"
        args=[sys.executable,"-B","train.py","--out",str(dest),"--initialize-base",str(parent),"--board-clock",mode,"--size","small",
              "--device","cuda","--precision","fp16","--deck-view","remaining","--envs","512","--threads","4","--torch-threads","2",
              "--horizon","16","--epochs","2","--minibatch","512","--history","24","--seed",str(seed),"--lr","0.0001",
              "--opponent-fraction","0.2","--history-pool","2","--snapshot-every","64","--warmup","1","--checkpoint",
              "--updates","3","--save-every","3","--log-every","1","--max-seconds",str(int(END-time.time()-12))]
        with dest.with_suffix(".log").open("w",encoding="utf8") as handle:
            try:
                trial=subprocess.run(args,cwd=LAB,env=dict(os.environ,SWB_CORE_ROOT=str(root)),stdout=handle,stderr=subprocess.STDOUT,
                    timeout=max(1,END-time.time()))
                rc=trial.returncode
            except subprocess.TimeoutExpired:rc=124
        if rc or not (dest/"summary.json").exists():
            details.append(dict(seed=seed,mode=mode,complete=False,status=rc,log=dest.with_suffix(".log").name));break
        run=json.loads((dest/"run.json").read_bytes());s=json.loads((dest/"summary.json").read_bytes());u=json.loads((dest/"latest.json").read_bytes())
        assert run["spec"]["weights_only_parent"]==plan["parent"] and u["decisions"]==24576
        measured=s["timed"];assert measured["optimizer_steps"]==64 and measured["decisions"]==16384 and s["actor_max_weight_change"]>0
        pt=dest/u["path"]
        details.append(dict(seed=seed,mode=mode,complete=True,total_fresh_decisions=u["decisions"],timed_decisions=measured["decisions"],
            seconds=measured["seconds"],full_rate=s["full_ppo_decisions_per_s"],episodes=measured["episodes"],optimizer_steps=measured["optimizer_steps"],
            peak_bytes=s["peak_allocated_bytes"],env_seconds=measured["env_s"],update_seconds=measured["update_s"],
            checkpoint=pt.relative_to(LAB).as_posix(),checkpoint_sha256=sha(pt),report=(dest/"summary.json").relative_to(LAB).as_posix()))
        save(plan,details)
    save(plan,details)


def save(plan,details):
    by={(r["seed"],r["mode"]):r for r in details if r["complete"]}
    ratios=[by[s,"visible"]["seconds"]/by[s,"none"]["seconds"] for s,_ in plan["schedule"][::2] if (s,"visible") in by and (s,"none") in by]
    atomic_json(RAW/"current-batch-results.json",dict(plan=plan,details=details,paired_time_ratio=ratios,
        complete=len(details)==4 and all(r["complete"] for r in details),median_time_ratio=float(np.median(ratios)) if ratios else None))


if __name__=="__main__":main()
