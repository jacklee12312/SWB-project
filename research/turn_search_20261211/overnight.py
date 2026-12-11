"""Continue the one-off study with metered jobs and a verified independent closeout."""
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from owner import ROOT,PREV
from cloud_owner import meter, stop, atomic

CUTOFF=datetime.fromisoformat("2026-12-11T08:22:00+08:00").timestamp()
CHECK=datetime.fromisoformat("2026-12-11T08:27:00+08:00").timestamp()
QUEUE=("continuation_study","paired_replica","credit_control","exact_study","guided_study","longitudinal")

def event(kind,**data):
    with (ROOT/"raw/supervisor.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=kind,**data))+"\n")

def contracts():
    items=[]
    for path in sorted((ROOT/"raw").glob("swb-research-*/contract.json")):
        c=json.loads(path.read_bytes())
        items.append((path.parent,c))
    return items

def run():
    lock=(ROOT/"raw/supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    baseline=json.loads((ROOT/"CU_LEDGER.json").read_bytes())["events"][0]["account"]["balance"]
    last=None
    while time.time()<CUTOFF and not (ROOT/"raw/stop-study").exists():
        items=contracts()
        active=[(p,c) for p,c in items if not (p/"released.json").exists() and not (p/"guardian-released.json").exists()]
        if active:
            if active[-1][0]!=last:
                last=active[-1][0]
                event("watching",session=last.name)
            time.sleep(45)
            continue
        phases={c["mode"] for p,c in items}
        if "paired_primary" not in phases: raise RuntimeError("Initial paid run missing")
        completed=[p for p,c in items if (p/"finish.json").exists() and json.loads((p/"finish.json").read_bytes())["code"]==0]
        # A failed job requires diagnosis before any further paid work.
        reviews=ROOT/"raw/reviewed-failures.json"
        reviewed=set(json.loads(reviews.read_bytes())) if reviews.exists() else set()
        if any(p not in completed and p.name not in reviewed for p,c in items):
            reason="previous-job-needs-review"
        elif shutil.disk_usage(ROOT).free<1400*1024**2:
            reason="free-disk-under-1.4-GiB"
        elif CUTOFF-time.time()<2100:
            reason="closeout-window"
        else:
            reason=""
        admission=ROOT/"raw/guided-admission.json"
        guided_ready=admission.is_file() and json.loads(admission.read_bytes()).get("admitted")
        todo=[m for m in QUEUE if m not in phases and (m!="guided_study" or guided_ready)]
        if not todo or reason:
            state=reason or "queue-complete"
            if last!=state:event("idle",reason=state);last=state
            time.sleep(45)
            continue
        a=meter()
        used=baseline-a["balance"]
        if a["active"] or a["rate"] or used+24*1.34+5>50 or used>=40:
            if last!="budget":event("no-admission",account=a);last="budget"
            time.sleep(45)
            continue
        mode=todo[0]
        cap=min(9.7, .2 + 1.34*(CUTOFF-time.time())/3600)
        event("submit",mode=mode,job_cu=cap,account=a)
        with (ROOT/"raw"/(mode+"-owner.log")).open("a") as stream:
            proc=subprocess.Popen([sys.executable,"-B","-u",str(ROOT/"owner.py"),"--mode",mode,"--max-rate","1.34","--job-cu",str(cap)],
                                  stdout=stream,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if time.time()>=CUTOFF or (ROOT/"raw/stop-study").exists():
                    for path,c in contracts():
                        if c["mode"]==mode and not (path/"released.json").exists():
                            (path/"terminate").touch()
                time.sleep(12)
        event("owner-exit",mode=mode,code=proc.returncode)
        if proc.returncode and not any(c["mode"]==mode for _,c in contracts()):
            event("admission-setup-failed",mode=mode)
            break
    for path,c in contracts():
        if not (path/"released.json").exists() and not (path/"guardian-released.json").exists():
            (path/"terminate").touch()
            checked=stop(c["session"],path)
            atomic(path/"supervisor-released.json",checked)
    a=meter()
    event("preclose",account=a)
    if time.time()<CHECK and not (ROOT/"raw/stop-study").exists():
        while time.time()<CHECK:time.sleep(min(45,CHECK-time.time()))
    rc=subprocess.run([sys.executable,str(ROOT/"meter.py"),"final"]).returncode
    event("final-meter",code=rc)
    if rc:raise RuntimeError("Independent final meter was not idle")

if __name__=="__main__":run()

