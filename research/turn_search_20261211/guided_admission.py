"""Wait for the disjoint end-state bank, test guided PPO locally, then score an untouched dev panel."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from summarize import paired,interval
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
CUTOFF=datetime.fromisoformat("2026-12-11T07:35:00+08:00").timestamp()
def data(p):return json.loads(p.read_bytes())
def command(label,argv):
    with (RAW/(label+".log")).open("w") as log:
        proc=subprocess.Popen([sys.executable,"-B","-u",*map(str,argv)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if time.time()>=CUTOFF or (RAW/"stop-study").exists():
                proc.terminate();proc.wait(timeout=30)
                raise TimeoutError(label)
            time.sleep(5)
        if proc.returncode:raise RuntimeError(label+" failed")
def run():
    bank=RAW/"end-critic-stream";receipt=bank/"fit.json"
    while not receipt.exists():
        if time.time()>CUTOFF or (RAW/"stop-study").exists():return
        time.sleep(25)
    fit=data(receipt)
    if fit["scores"]["test"]["games"]<100 or fit["scores"]["test"]["brier"]>=.25:
        result=dict(admitted=False,reason="End-value test Brier or independent game count",critic=fit["scores"]["test"])
    else:
        args=["--mode","guided","--parent",RAW/"parent.pt","--guide",RAW/"parent.pt","--end-value",bank/"value.npz"]
        train=RAW/"local-guided-smoke"
        if not (train/"weights-0001.pt").exists():
            command("guided-training-smoke",["experiment.py","train",*args,"--out",train,"--device","cpu","--threads",2,"--games",4,"--updates",1,"--minibatches",12,"--epochs",1])
        m=json.loads((train/"learning.jsonl").read_text().splitlines()[-1])
        assert m["optimizer_steps"] and m["changed_actor"]>0 and m["guided_simulated_steps"]>0 and m["committed_continuations"]>0
        dev=RAW/"dev-guided"
        if not (dev/"arena.json").exists() or not data(dev/"arena.json")["complete"]:
            command("guided-development",["experiment.py","eval",*args,"--out",dev,"--rival",RAW/"parent.pt",
                    "--rival-mode","action","--games",49,"--batch",32,"--seed",673449000,"--device","cuda"])
        panel=data(dev/"arena.json");v=interval(list(paired(panel["records"]).values()))
        result=dict(admitted=v["mean"]>=.40 and panel["stats"]["committed_continuations"]>=30,
                    criteria="49 distinct paired openings; at least .40 score; at least 30 real suffix commands; independent value Brier < .25",
                    critic=fit["scores"]["test"],development=v,smoke_updates=m["optimizer_steps"],committed=panel["stats"]["committed_continuations"])
    temp=RAW/"guided-admission.tmp"
    temp.write_text(json.dumps(result,indent=2));temp.replace(RAW/"guided-admission.json")
    print(result)
if __name__=="__main__":run()

