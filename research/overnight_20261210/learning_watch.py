"""Run real frozen evaluations on newly completed checkpoints without occupying the training GPU."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-10T08:17:00+08:00").timestamp()
PILOT=RAW/"tiny-1m-local"
def log(event,**kw):
    with (RAW/"learning-watch.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**kw))+"\n")
def launch(name,argv,runtime="ppo-v4a-runtime"):
    out=RAW/(name+".json")
    if out.exists():return
    if time.time()>=END-150:return
    flag=RAW/(name+".watch-failed")
    if flag.exists():return
    log("evaluate",name=name)
    env=dict(os.environ,SWB_CORE_ROOT=str(RAW/runtime))
    with (RAW/(name+".log")).open("a") as f:
        try:
            result=subprocess.run([sys.executable,"-B","-u",*map(str,argv),"--out",str(out)],cwd=ROOT,env=env,
                                  timeout=max(45,END-time.time()),stdout=f,stderr=subprocess.STDOUT)
            status=result.returncode
        except subprocess.TimeoutExpired:status=124
    if status:flag.write_text(str(status))
    log("finished",name=name,status=status)
def arena(name,agent,opp,seeds,seed,runtime="ppo-v4a-runtime"):
    launch(name,["evaluate.py","--checkpoint",agent,"--opponent",opp,"--seeds",seeds,"--seed",seed,"--device","cpu"],runtime)
def tactics(name,cp,runtime="ppo-v4a-runtime"):
    launch(name,["tactics_extended.py",*[e for p in cp for e in ("--checkpoint",p)],"--device","cpu"],runtime)
def at_least(path,update):
    files=[p for p in sorted(path.glob("update-*.pt")) if int(p.stem[7:])>=update]
    return files[0] if files else None
def main():
    initial=PILOT/"update-0000000.pt"
    while time.time()<END-150:
        one=at_least(PILOT,1024)
        if one:
            tactics("tactics-tiny-1m",[initial,one])
            arena("tiny-1m-vs-board",one,"board",6,9360187)
        for session in sorted(RAW.glob("swb-research-*/results/learn")):
            cp=at_least(session,512)
            if cp and one:
                cloud0=RAW/"swb-research-1209-124559/results/learn/update-0000000.pt"
                tactics("tactics-small-1m",[cloud0,cp])
                arena("small-1m-vs-frozen-init",cp,cloud0,6,9107361)
                arena("small-1m-vs-tiny-1m",cp,one,6,9107361)
                arena("small-1m-vs-board",cp,"board",6,9360187)
        if one:
            for million in (2,4,6,8,10):
                cp=at_least(RAW/"tiny-extended",(million*1000000+1023)//1024)
                if cp:
                    tactics(f"tactics-tiny-{million}m",[cp])
                    arena(f"tiny-{million}m-vs-frozen-1m",cp,one,4,9086931)
                    arena(f"tiny-{million}m-vs-board",cp,"board",4,9360187)
        time.sleep(25)
if __name__=="__main__":main()
