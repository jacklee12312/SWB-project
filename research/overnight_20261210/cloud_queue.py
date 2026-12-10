"""Run sequential, preflight-gated studies. The allocation owner retains the release and billing guard."""
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
from cloud_owner import meter

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
CLOSE=datetime.fromisoformat("2026-12-10T08:15:00+08:00").timestamp()
def record(stage,**extra):
    with (RAW/"cloud-queue.jsonl").open("a") as log:
        log.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**extra))+"\n")
def wait(p):
    while time.time()<CLOSE-900:
        if p.exists():return True
        time.sleep(40)
    return False
def run(mode,core,budget,decisions=1048576,resume=None,retry_after=None,max_rate=1.6):
    if time.time()>CLOSE-1100:return False
    # Superseded failures must be named explicitly; every other allocation still blocks a duplicate.
    superseded={retry_after} if isinstance(retry_after,str) else set(retry_after or ())
    for p in RAW.glob("swb-research-*/contract.json"):
        if json.loads(p.read_bytes()).get("mode")==mode:
            released=(p.parent/"released.json").exists()
            success=(p.parent/"finish.json").exists() and json.loads((p.parent/"finish.json").read_bytes())["code"]==0
            if p.parent.name in superseded and released and not success:
                continue
            return success and released
    a=meter()
    if a["active"] or a["rate"]:record("not_idle",account=a);return False
    cmd=[sys.executable,"-u",str(ROOT/"cloud_owner.py"),"--core",str(core),"--mode",mode,"--job-cu",str(budget),"--decisions",str(decisions)]
    cmd.extend(["--max-rate",str(max_rate)])
    if resume is not None:cmd.extend(["--resume",str(resume)])
    record("study_admission",mode=mode,budget_cu=budget,account=a)
    with (RAW/("cloud-"+mode+"-owner.log")).open("a") as log:
        result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    record("owner_returned",mode=mode,status=result.returncode,account=meter())
    return result.returncode==0
def main():
    pilot=RAW/"swb-research-1209-124559"
    if not wait(pilot/"released.json"):return
    if not (pilot/"results/small-128/summary.json").exists():record("pilot_profile_missing");return
    learning_done=(pilot/"results/learn/summary.json").exists()
    if not learning_done:
        checkpoints=sorted((pilot/"results/learn").glob("update-*.pt"))
        if len(checkpoints)>1:
            learning_done=run("resume_pilot",RAW/"ppo-v4a-runtime",4.8,resume=checkpoints[-1])
    # FP16 vs software-supported BF16, parallelism and independently fenced transfer timing on the same model and encoding.
    if not run("precision",RAW/"ppo-v4a-runtime",1.45):return
    # Only spend on deck-information learning after a successful pilot and true paired privacy regression.
    preflight=RAW/"study-ready.json"
    if not wait(preflight):return
    try: qualification=json.loads(preflight.read_bytes())
    except ValueError:return
    if not qualification["ready"] or not learning_done:return
    # Same machine, schedule, seed, and parameter count between arms. Profile inside the same session first.
    run("obsstudy",RAW/"validation-runtime",5.2)
if __name__=="__main__":main()
