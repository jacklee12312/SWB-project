"""Compare independently trained million-decision policies against one common frozen learner."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from paired_progress import score_changes
from runtime import sha
from train import atomic_json, clock

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
STOP=datetime.fromisoformat("2026-12-10T08:19:00+08:00").timestamp()


def main():
    reference,=RAW.glob("swb-research-*/results/study-remaining/update-0000128.pt")
    root=RAW/"pov9-runtime"
    cfg=dict(registered=clock(),seed=70139567,chances_per_matchup=4,reference=sha(reference),rules=sha(root/"python/swb_core.pyd"),
             protocol="Follow-up to first independent seed's initial-policy comparison. Both independent 1,048,576-decision r65 policies face the same older frozen 1,048,576-decision Small on v9 rules, same openings and both seats; compare these scores opportunity by opportunity. When both are complete also play them directly. All take greedy legal actions. Distinct training seeds; interval conditional on these checkpoints.")
    plan=RAW/"replica-strength-design.json";atomic_json(plan,cfg)
    weights={}
    rows={}
    runs={}
    def arena(tag,pilot,opponent):
        p=RAW/("independent-strength-"+tag+".json")
        if not p.is_file():
            if STOP-time.time()<150:return False
            args=[sys.executable,"-B","evaluate.py","--checkpoint",str(pilot),"--opponent",str(opponent),"--seed",str(cfg["seed"]),
                  "--seeds","4","--device","cpu","--threads","2","--batch","56","--out",str(p)]
            with p.with_suffix(".log").open("w",encoding="utf-8") as log:
                try:status=subprocess.run(args,cwd=LAB,env=dict(os.environ,SWB_CORE_ROOT=str(root)),timeout=max(1,STOP-time.time()),stdout=log,stderr=subprocess.STDOUT)
                except subprocess.TimeoutExpired:return False
            if status.returncode:return False
        v=json.loads(p.read_bytes());assert v["checkpoint_sha256"]==sha(pilot) and v["opponent_sha256"]==sha(opponent)
        runs[tag]=v
        rows[tag]=dict(score=v["score"],ci=v["paired_95_interval"],games=v["games"],wins=v["wins"],draws=v["draws_or_truncations"],source=p.name)
        result=dict(complete=False,rows=rows,design_sha=sha(plan))
        if "983" in runs and "647" in runs:result["same_reference_983_minus_647"]=score_changes(runs["647"],runs["983"])
        result["complete"]=len(runs)==3
        atomic_json(RAW/"replica-strength.json",result)
        return True
    for seed in (647,983):
        while time.time()<STOP-150:
            checkpoint=next(RAW.glob(f"swb-research-*/results/replica-{seed}/update-0000128.pt"),None)
            if checkpoint and checkpoint.stat().st_size>100000000:break
            time.sleep(min(18,max(0,STOP-150-time.time())))
        else:return
        weights[seed]=checkpoint
        if not arena(str(seed),checkpoint,reference):return
    arena("647-vs-983",weights[647],weights[983])


if __name__=="__main__":main()
