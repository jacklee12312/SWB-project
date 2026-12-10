"""Evidence-gated local experiments. Each subprocess owns its outputs and time budget."""
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
CUTOFF=datetime.fromisoformat("2026-12-10T08:14:00+08:00").timestamp()
GPU_STOP=CUTOFF-900
PILOT=RAW/"tiny-1m-local"
def record(event,**kw):
    with (RAW/"local-queue.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**kw))+"\n")
def run(name,argv,limit):
    if limit-time.time()<60:
        record("skipped_deadline",name=name);return False
    record("started",name=name)
    with (RAW/(name+".log")).open("a",encoding="utf8") as f:
        p=subprocess.Popen([sys.executable,"-B","-u",*map(str,argv)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        try:
            status=p.wait(timeout=max(5,limit-time.time()))
        except subprocess.TimeoutExpired:
            p.terminate();p.wait(timeout=30);status=-1
    record("finished",name=name,status=status)
    return status==0
def wait_for(path,deadline):
    while time.time()<deadline:
        if path.exists():return True
        time.sleep(20)
    return False
def evaluate(name,cp,opponent,seeds,seed,device="cpu"):
    dest=RAW/(name+".json")
    if not dest.exists():
        if not run(name,["evaluate.py","--checkpoint",cp,"--opponent",opponent,"--seeds",seeds,"--seed",seed,
                     "--device",device,"--out",dest],CUTOFF): return None
    return json.loads(dest.read_bytes())
def train(name,updates,seed,history=24,resume=None,limit=None):
    dest=RAW/name
    if (dest/"summary.json").exists():return True
    limit=min(limit or GPU_STOP,GPU_STOP)
    extras=["--resume",resume] if resume else ["--keep-initial"]
    return run(name,["train.py","--out",dest,"--size","tiny","--precision","bf16","--envs",64,"--horizon",16,
                     "--epochs",2,"--minibatch",128,"--threads",4,"--torch-threads",2,"--seed",seed,"--history",history,
                     "--checkpoint","--save-every",128,"--history-pool",2,"--snapshot-every",128,"--opponent-fraction",.2,
                     "--warmup",2,"--updates",updates,"--max-seconds",max(1,limit-time.time()-55),*extras],limit)
def latest(folder):
    return sorted(folder.glob("update-*.pt"))[-1]
def fire():
    pinned=RAW/"ppo-v4a-runtime"
    if (pinned/"python/swb_core.pyd").exists():
        os.environ["SWB_CORE_ROOT"]=str(pinned)
    # Midpoint tests use selection seeds. Holdout results do not change these checkpoints.
    init=PILOT/"update-0000000.pt"
    if not wait_for(init,GPU_STOP): return
    for it in [256,512,768]:
        cp=PILOT/f"update-{it:07d}.pt"
        if not wait_for(cp,GPU_STOP):return
        evaluate("tiny-"+str(it)+"-vs-face",cp,"face",3,8083901)
    if not wait_for(PILOT/"summary.json",GPU_STOP):return
    best=latest(PILOT)
    initial=evaluate("tiny-initial-vs-face",init,"face",4,8083901)
    fixed=evaluate("tiny-1m-vs-init",best,init,8,9001003,"cuda")
    face=evaluate("tiny-1m-vs-face",best,"face",8,9001003,"cuda")
    random=evaluate("tiny-1m-vs-random",best,"random",4,9001003,"cuda")
    ref=evaluate("tiny-initial-holdout-vs-face",init,"face",8,9001003,"cuda")
    if not all([initial,fixed,face,random,ref]):return
    gate=fixed["paired_95_interval"][0]>.5 and face["score"]>=ref["score"] and sum(c["correct"] for c in fixed["tactical"])>=2
    record("promotion_decision",positive=gate,frozen=fixed["score"],face=face["score"],initial_face=ref["score"])
    # Matched model/seed/decisions/PPO apart from the number of explicit history tokens.
    if time.time()<GPU_STOP-3600:
        if train("tiny-h0-1m",1024,41,history=0):
            ablation=latest(RAW/"tiny-h0-1m")
            evaluate("tiny-h0-vs-h24",ablation,best,8,9091223,"cuda")
            evaluate("tiny-h0-vs-face",ablation,"face",8,9001003,"cuda")
    # Estimate sustainable rate from real pilot records and bound wall time at training level.
    if gate and time.time()<GPU_STOP-900:
        progression=RAW/"tiny-extended"
        if train("tiny-extended",8742,41,resume=best,limit=GPU_STOP):
            final=latest(progression)
            evaluate("tiny-extended-vs-1m",final,best,8,9050287,"cuda")
            evaluate("tiny-extended-vs-face",final,"face",8,9050287,"cuda")
    elif time.time()<GPU_STOP-1800:
        # A fresh training seed tests the instability hypothesis without escalating a failed run.
        if train("tiny-repeat-seed73",1024,73):
            cp=latest(RAW/"tiny-repeat-seed73")
            evaluate("tiny-seed73-vs-face",cp,"face",8,9001003,"cuda")
    record("queue_complete")
if __name__=="__main__":fire()
