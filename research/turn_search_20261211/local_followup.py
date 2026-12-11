"""Run local tactical and compute-matched evaluations as verified cloud weights arrive."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
OUT=RAW/"followup"
CUTOFF=datetime.fromisoformat("2026-12-11T08:19:00+08:00").timestamp()

def event(stage,**data):
    with (RAW/"local-followup.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**data))+"\n")

def sources():
    found={}
    for cp in RAW.glob("swb-research-*/results/s*/weights-*.pt"):
        cfile=cp.parents[2]/"contract.json"
        if not cfile.exists():continue
        mode=json.loads(cfile.read_bytes())["mode"]
        arm=cp.parent.name
        if "-" not in arm:continue
        seed,kind=arm.split("-",1)
        step=int(cp.stem.split("-")[1])
        found[mode,int(seed[1:]),kind,step]=cp
    return found

def tasks():
    found=sources()
    jobs=[]
    for (phase,seed,arm,step),cp in sorted(found.items()):
        final=48 if phase=="longitudinal" else 12
        if step!=final:continue
        tag=f"{phase}-s{seed}-{arm}-{step}"
        dest=OUT/("tactic-"+tag+".json")
        jobs.append((0,"tactic-"+tag,dest,["tactical_eval.py","--checkpoint",cp,"--out",dest,"--device","cpu"]))
    # The long matched arenas run in the metered T4 credit-control allocation.
    # Use the desktop for short deterministic checks as artifacts arrive.
    return sorted(jobs,key=lambda x:x[1])

def complete(path):
    if not path.is_file():return False
    try:
        obj=json.loads(path.read_bytes())
        return obj.get("complete",obj.get("verified_labels")==240)
    except (ValueError,OSError):return False

def run():
    OUT.mkdir(exist_ok=True)
    failures={}
    while time.time()<CUTOFF and not (RAW/"stop-study").exists():
        initial=RAW/"frozen-seed701/arena.json"
        if initial.is_file() and not complete(initial) and time.time()-initial.stat().st_mtime<900:
            time.sleep(30)
            continue
        pending=[j for j in tasks() if not complete(j[2]) and failures.get(j[1],0)<2]
        if not pending:time.sleep(30);continue
        _,name,dest,argv=pending[0]
        event("start",name=name)
        with (OUT/(name+".log")).open("a") as stream:
            proc=subprocess.Popen([sys.executable,"-B","-u",*map(str,argv)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if time.time()>=CUTOFF or (RAW/"stop-study").exists():
                    proc.terminate()
                    try:proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    break
                time.sleep(6)
        success=proc.returncode==0 and complete(dest)
        event("completed" if success else "failed",name=name,code=proc.returncode)
        if not success:failures[name]=failures.get(name,0)+1

if __name__=="__main__":run()

