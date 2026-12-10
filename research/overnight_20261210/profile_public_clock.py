"""Interleave full local PPO timing runs for the v4b parent and opt-in v8 public-clock actor."""
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
LAB=RAW.parent
STOP=datetime.fromisoformat("2026-12-10T08:20:00+08:00").timestamp()
START_BY=datetime.fromisoformat("2026-12-10T08:08:00+08:00").timestamp()


def main():
    core=load_engine()
    target=json.loads((RAW/"clock-study-admission.json").read_bytes())["selected_updates"]
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    design=dict(binding=sha(core.__file__),parent=sha(parent),seeds=[841,947,1031,1247],envs=64,horizon=8,
                minibatch=128,updates=8,warmup=2,epochs=2,precision="fp16",device="local RTX 3050",
                cycle="base then visible, reverse for the second seed and alternate thereafter",
                admission="Only after Tiny has a terminal run summary and both local discount training arms have their selected checkpoints. Start by 08:08 and stop before 08:20. No paid assignment.",
                scope="Each arm starts the same 10M weights and seed; the visible actor adds a zero-initialized v8 board-clock readout that is optimized normally. Inference, environment, transfer, rollout and real Adam steps are included. The two arms' command trajectories need not remain equal after parameter updates.")
    atomic_json(RAW/"board-clock-ppo-profile-design.json",design)
    while time.time()<START_BY:
        if (RAW/"tiny-extended/summary.json").is_file() and all((RAW/f"clock-ppo-{m}"/f"update-{target:07d}.pt").is_file() for m in ("command","turn")):break
        time.sleep(35)
    else:
        atomic_json(RAW/"board-clock-ppo-profile.json",dict(design=design,admitted=False,reason="other registered local training remained active"));return
    allruns=[];pairs=[]
    for block,seed in enumerate(design["seeds"]):
        lookup={}
        for mode in (("base","visible") if block%2==0 else ("visible","base")):
            if time.time()>STOP-45:break
            dest=RAW/f"board-clock-speed-{seed}-{mode}"
            args=["train.py","--size","small","--discount-clock","command","--deck-view","remaining","--initialize-base",str(parent),
                  "--device","cuda","--envs","64","--threads","4","--torch-threads","2","--horizon","8","--epochs","2","--updates","8",
                  "--warmup","2","--minibatch","128","--precision","fp16","--seed",str(seed),"--opponent-fraction","0",
                  "--board-clock","visible" if mode=="visible" else "none","--out",str(dest),"--max-seconds",str(max(1,int(STOP-time.time()-10)))]
            if not (dest/"summary.json").exists():
                with dest.with_suffix(".log").open("w") as log:
                    try:p=subprocess.run([sys.executable,"-B",*args],cwd=LAB,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,STOP-time.time()))
                    except subprocess.TimeoutExpired:break
                if p.returncode:break
            summary=json.loads((dest/"summary.json").read_bytes())
            timing=summary["timed"]
            if timing["decisions"]!=6*64*8:break
            item=dict(seed=seed,mode=mode,full_rate=summary["full_ppo_decisions_per_s"],rollout_rate=summary["rollout_decisions_per_s"],
                      decisions=timing["decisions"],actual_optimizer_steps=timing["optimizer_steps"],time=timing["seconds"],
                      env_seconds=timing["env_s"],update_seconds=timing["update_s"],peak_allocated_bytes=summary["peak_allocated_bytes"],
                      source=dest.name+"/summary.json")
            lookup[mode]=item;allruns.append(item)
        if len(lookup)==2:pairs.append(lookup["visible"]["time"]/lookup["base"]["time"])
        atomic_json(RAW/"board-clock-ppo-profile.json",dict(design=design,admitted=True,complete_pairs=len(pairs),runs=allruns,
                    pair_v8_time_over_v4b=pairs,median_ratio=statistics.median(pairs) if pairs else None))
        if len(lookup)!=2:break


if __name__=="__main__":main()
