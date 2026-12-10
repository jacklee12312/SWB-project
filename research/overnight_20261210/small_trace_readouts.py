"""Complete all preregistered replays on a common, immutable stochastic Small trajectory."""
from pathlib import Path
import os
import subprocess
import sys
import time
import zipfile

from learning_watch import END,RAW,ROOT


def main():
    bank=RAW/"hand-exposure-small4m.npz"
    while time.time()<END-600:
        if bank.is_file() and zipfile.is_zipfile(bank):break
        time.sleep(55)
    else:return
    cp=RAW/"swb-research-1209-151913/results/scale-learn/update-0000512.pt"
    tasks=[
        ("v61","hand-exposure-small4m.json","hand_exposure.py",["--data",bank]),
        ("v61","projection-delta-small4m.json","projection_difference.py",["--data",bank,"--policy",cp]),
        ("v62","attack-exposure-small4m.json","attack_exposure.py",["--data",bank]),
        ("v62","natural-order-small4m.json","natural_order_twins.py",["--data",bank]),
        ("v62","history-budget-small4m.json","history_budget.py",["--data",bank]),
        ("v63","cost-exposure-small4m.json","cost_exposure.py",["--data",bank]),
        ("v63","discount-exposure-small4m.json","discount_exposure.py",["--data",bank]),
        ("v63","residual-hand-small4m.npz","residual_hand_samples.py",["--behavior","small4m","--trace",bank]),
        ("v63","residual-hand-forecast-with-small.json","residual_hand_forecast.py",[])]
    for version,file,script,args in tasks:
        out=RAW/file
        if out.exists():continue
        env=dict(os.environ,SWB_CORE_ROOT=str(RAW/(version+"-runtime")))
        with out.with_suffix(".run.log").open("a") as log:
            result=subprocess.run([sys.executable,"-B",script,*map(str,args),"--out",str(out)],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(60,END-time.time()))
        print(script,result.returncode,flush=True)
        if time.time()>=END:break


if __name__=="__main__":main()
