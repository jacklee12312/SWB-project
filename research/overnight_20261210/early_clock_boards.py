"""Run each registered fixed-opponent comparison immediately after its own weight is durable."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from future_rules import study_core

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-10T08:20:00+08:00").timestamp()


def main():
    decision=json.loads((RAW/"clock-study-admission.json").read_bytes())
    if not decision["admitted"]:return
    target=decision["selected_updates"]
    design=json.loads((RAW/"clock-study-design.json").read_bytes())
    env=os.environ|{"SWB_CORE_ROOT":str(study_core(RAW))}
    for mode in ("command","turn"):
        weight=RAW/f"clock-ppo-{mode}"/f"update-{target:07d}.pt"
        while not weight.exists() and time.time()<END-150:time.sleep(45)
        if not weight.exists() or time.time()>END-150:return
        final=RAW/f"clock-{mode}-vs-board.json"
        if final.is_file():continue
        staged=RAW/f"clock-early-{mode}-vs-board.json"
        args=[sys.executable,"-B","evaluate.py","--checkpoint",str(weight),"--opponent","board",
              "--seed",str(design["evaluation_seed"]),"--seeds","4","--device","cpu","--batch","56","--threads","2","--out",str(staged)]
        with staged.with_suffix(".log").open("a") as log:
            try:result=subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,END-time.time()))
            except subprocess.TimeoutExpired:return
        if result.returncode or not staged.is_file():return
        data=json.loads(staged.read_bytes());assert data["games"]==224 and data["seed"]==design["evaluation_seed"]
        if not final.exists():staged.replace(final)


if __name__=="__main__":main()
